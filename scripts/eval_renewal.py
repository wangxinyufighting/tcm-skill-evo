"""Score the locked version-aware programs. Report the price of stale evidence separately."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_renewal
import numpy as np
from audit_scoped import author, recount
from bench_renewal import CONTROLS, collect
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY, fresh
from eval_bridge import KEYS
from eval_motifs import labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from renewal_inputs import DOCS, PRIOR, ROOT, STUDIES, freeze, test_inputs

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

EXTRA = ("unnested", "rare", "head")


def extra(pred, targets):
    result = []
    for key, complete, rare, head in targets:
        selected = set(pred[key][:5])
        result.append([len(selected & group)/5 for group in (complete, rare, head)])
    return np.array(result)


def edits(pred, old, targets, repeat):
    result = dict.fromkeys(("changed", "changed5", "swaps", "added", "removed", "better", "worse", "net"), 0)
    for (key, y), same in zip(targets, repeat, strict=True):
        a, b = pred[key], old[key]
        if set(a) != set(b) or (same and a != b):
            raise ValueError("different shortlist or changed repeated text")
        before, after = set(b[:5]), set(a[:5])
        added, removed = after-before, before-after
        gain = len(added & y)-len(removed & y)
        for k, v in zip(result, (a != b, bool(added), len(added), len(added & y), len(removed & y),
                                 gain > 0, gain < 0, gain), strict=True):
            result[k] += int(v)
    return result


def contrasts(groups, brief, sensitivity, repeats):
    pairs = {"refresh": ("old_more", "stale"), "old_more": ("stale",), "pilot": ("prior",),
             "grid": ("prior",), "restart": ("prior",), "matched": ("hidden_matched", "restart_matched")}
    by_pair = {a: paired(groups, {k: brief[k] for k in (a, *vs)}, a, KEYS, repeats) for a, vs in pairs.items()}
    return {"contrasts": by_pair, "sensitivity": {k: dict(zip(EXTRA, v.mean(0).tolist(), strict=True))
                                                  for k, v in sensitivity.items()},
            "extra": paired(groups, {k: sensitivity[k] for k in ("agent", "prior", "grid", "pilot", "restart")},
                            "agent", EXTRA, repeats)}


def evaluate(study, signed, lock):
    past, blind, _, repeated = test_inputs(study)
    ranks, receipt = collect(study, blind, lock)
    if (receipt != signed or read_json(ROOT / study / "test/submission.json")
            != {"lock": digest(lock), "plan": plan(blind), "receipt": receipt}):
        raise ValueError("unsubmitted predictions")
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    previous = read_json(PRIOR / "scores.json")
    ref = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
    targets = digest([(r.cid, r.herbs) for r in rows])
    if plan(blind) != plan(rows) or targets != ref["targets"]:
        raise ValueError("changed labels")
    groups = [c.group if study == "sdpr" else text_key(c.text) for c in rows]
    counts = Counter(h for c in past for h in c.herbs)
    head = {h for h, _ in counts.most_common(20)}
    rare = {h for h, n in counts.items() if 1 <= n <= 10}
    keys = [(r.key, set(r.herbs)) for r in rows]
    terms = [(k, {h for h in y if not any(h != v and h in v for v in y)}, rare & y, head & y) for k, y in keys]
    scores, values, checks, multi, changed, sensitivity = {}, {}, [], {}, {}, {}
    for k, pred in ranks.items():
        table = row_scores(rows, pred, head)
        scores[k] = dict(zip(ROW, table.mean(0).tolist(), strict=True))
        values[k] = table[:, [0, 2, -1]]
        other, _ = recount(pred, keys, head)
        checks.extend(abs(scores[k][key]-v) for key, v in other.items())
        sensitivity[k] = extra(pred, terms)
        if study == "sdpr":
            records = metric_rows(rows, pred, ks=(5, 20))
            multi[k] = np.asarray([[item[z] for z in MULTI] for item in records])
            scores[k].update(dict(zip(MULTI, multi[k].mean(0).tolist(), strict=True)))
        if not k.endswith("_joint"):
            changed[k] = edits(pred, ranks["prior"], keys, repeated)
    if scores["prior"] != ref["scores"]["agent"] or not max(checks) < 1e-10:
        raise ValueError("different comparator or score")
    study_result = {"targets": targets, "n": len(rows), "n_groups": len(set(groups)), "repeat": int(repeated.sum()),
                    "scores": scores, "changes": changed, "audit": {"checked": len(checks), "max_error": max(checks)}}
    repeats = lock["bootstrap"]
    if not study.isdigit():
        study_result.update(contrasts(groups, values, sensitivity, repeats))
        study_result["deltas"] = paired(groups, values, "agent", KEYS, repeats)
    if study == "sdpr":
        study_result["multi"] = paired(groups, multi, "agent_joint", MULTI, repeats)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        study_result["author"] = {k: author(rows, ranks[k], scores[k], fn, refs)
                                  for k in ("agent", "agent_joint", "grid_joint")}
    print(study, {k: changed[k]["net"] for k in ("agent", "restart", "grid", "pilot", "hidden")}, flush=True)
    return study_result, groups, values, sensitivity


def main():
    lock, signed = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted"))
    if (signed["lock"] != digest(lock) or signed["studies"].keys() != set(STUDIES)
            or signed["code"] != digest(Path(bench_renewal.__file__).read_text(encoding="utf8"))):
        raise ValueError("different submission")
    result = {"submitted": digest(signed)}
    runs, all_groups, slices, extra_parts = {}, [], [], []
    for s in STUDIES:
        entry, groups, values, detail = evaluate(s, signed["studies"][s], lock)
        if s.isdigit():
            runs[s] = entry
            all_groups.extend(groups)
            slices.append(values)
            extra_parts.append(detail)
        else:
            result[s] = entry

    def merge(parts):
        return {k: np.vstack([v[k] for v in parts]) for k in parts[0]}

    total = combined(runs, all_groups, slices, lock["bootstrap"])
    total.update(contrasts(all_groups, merge(slices), merge(extra_parts), lock["bootstrap"]))
    total["changes"] = {k: {z: sum(v["changes"][k][z] for v in runs.values()) for z in item}
                        for k, item in next(iter(runs.values()))["changes"].items()}
    total["passed"] = {k: total["deltas"][k]["p5"]["ci95"][0] > 0 for k in CONTROLS}
    result["hba"] = {**total, "runs": runs}
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
