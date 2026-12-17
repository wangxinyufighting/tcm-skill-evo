"""Apply exactly the same reference-only substring check to prior skills and external baselines."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from bench_bridge import controls
from compare_case_skills import match
from coverage_inputs import DIRECTORY, DOCS, REPORTS, ROOT, TASKS, cases, freeze
from eval_motifs import labels
from eval_scoped import paired

from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

KEYS = ("p5", "p20")


def readout(rows, pred, ref):
    observations = []
    total = np.zeros(2)
    for c, gold in rows:
        short = {h for h in gold if any(h != t and h in t for t in gold)}
        rank = pred[c.key]
        kept = []
        for j, k in enumerate((5, 20)):
            matches = set(rank[:k]) & gold
            total[j] += len(matches)
            kept.append(len(matches-short)/k)
        observations.append(kept)
    if not np.allclose(total, [ref[k]*int(k[1:])*len(rows) for k in KEYS], atol=1e-6, rtol=0.):
        raise ValueError("changed numerator")
    return np.array(observations)


def study(s, old, new, checked, trial):
    _, blind, _, _ = cases(s, "test")
    prev = old["sdpr"] if s == "sdpr" else old["hba"]["runs"][s]
    others = controls(s, blind)
    keys = ["LR_plus", "kNN50_plus"]
    if s == "sdpr":
        keys.extend(["LR", "RAG", "RAG_plus", "DeepSeek", "MLkNN", "SDPR", "SMGCN42", "MLkNN_plus"])
    ranks = {k: others[k] for k in keys}
    for k in ["agent", "grid"] + (["agent_joint"] if s == "sdpr" else []):
        ranks[k] = match(ROOT / s / "test" / k / "predictions.json", blind)
    if any(digest(v) != checked["rankings"][k] for k, v in ranks.items()):
        raise ValueError("inconsistent predictions")
    references = dict(prev["scores"])
    if s != "sdpr":
        for k in ("agent", "full", "grid"):
            name = "coverage_"+k
            ranks[name] = match(DIRECTORY / s / "test" / k / "predictions.json", blind)
            if digest(ranks[name]) != trial["studies"][s]["rankings"][k]:
                raise ValueError("changed completion")
            references[name] = new["hba"]["runs"][s]["scores"][k]
    rows = labels(s)
    if plan(rows) != plan(blind) or digest([(r.cid, r.herbs) for r in rows]) != prev["targets"]:
        raise ValueError("unverified labels")
    cases_gold = [(r, set(r.herbs)) for r in rows]
    count = [sum(any(v != w and v in w for w in gold) for v in gold) for r, gold in cases_gold]
    groups = [r.group if s == "sdpr" else text_key(r.text) for r in rows]
    values = {k: readout(cases_gold, pred, references[k]) for k, pred in ranks.items()}
    return groups, values, count


def summarize(records, ref):
    groups = [g for batch, _, _ in records for g in batch]
    sizes = [n for _, _, batch in records for n in batch]
    table = {k: np.vstack([a[k] for _, a, _ in records]) for k in records[0][1]}
    means = {k: dict(zip(KEYS, v.mean(0).tolist(), strict=True)) for k, v in table.items()}
    print(len(groups), sum(sizes), {k: round(100*v["p5"], 3) for k, v in means.items()}, flush=True)
    return {"n": len(groups), "groups": len(set(groups)), "affected": sum(n > 0 for n in sizes),
            "short": sum(sizes), "means": means, "deltas": paired(groups, table, ref, KEYS, 10000)}


def main():
    (old, signed), (new, trial) = [[read_json(folder / f"{k}.json") for k in ("scores", "submitted")]
                                   for folder in (DOCS, REPORTS)]
    if old["submitted"] != digest(signed) or new["submitted"] != digest(trial):
        raise ValueError("unverified scores")
    runs = {}
    for s in ("sdpr", *(k for k in TASKS if k.isdigit())):
        runs[s] = study(s, old, new, signed["studies"][s], trial)
    result = {"original": digest(old), "coverage": digest(new), "sdpr": summarize([runs.pop("sdpr")], "agent"),
              "hba": summarize(list(runs.values()), "coverage_agent")}
    freeze(REPORTS / "sensitivity.json", result)


if __name__ == "__main__":
    main()
