"""Post hoc sensitivity to duplicate prose, overt label mentions and source-link ambiguity."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_moments import OUT, REPORT, STUDIES, source
from compare_case_skills import match, paired_ci
from composition_cases import EXP, PRIMARY, ROOT, fresh
from eval_motifs import labels
from hba_cases import freeze

from tcm_evo.caseskills.neighbors import TextIndex
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("agent", "earlier_agent", "hidden", "first", "grid", "pilot", "long1", "long3", "LR")
FILTERS = ("all", "clean", "distant", "unseen_symptoms")


def subsets(train, rows, ambiguous):
    verify_split(train, rows)
    known = {text_key(c.text) for c in train}
    signatures = {c.group for c in train}
    vocab = re.compile("|".join(re.escape(h) for h in train[0].vocabulary if len(h) >= 2))
    clean = np.array([c.cid not in ambiguous and text_key(c.text) not in known
                      and not (vocab.pattern and vocab.search(c.text)) for c in rows])
    index = TextIndex(train)
    peak = np.empty(len(rows))
    for i in range(0, len(rows), 128):
        group = rows[i:i+128]
        z = index.vec.transform(c.text for c in group)
        peak[i:i+len(group)] = (z @ index.matrix).max(axis=1).toarray().ravel()
    return {"all": np.ones(len(rows), dtype=bool), "clean": clean, "distant": clean & (peak < .8),
            "unseen_symptoms": clean & np.array([c.group not in signatures for c in rows])}


def get(study, signature, report):
    train, blind, _, _ = source(study, "test")
    ambiguity = set(read_json(EXP / "inputs/audit.json")["test"]["ambiguous"]) if study == "sdpr" else set()
    masks = subsets(train, blind, ambiguity)
    if study == "sdpr" and int(masks["clean"].sum()) != 2945:
        raise ValueError("different linkage filter")
    rankings = {}
    for k in ARMS:
        file = OUT / study / "test" / k / "predictions.json"
        if k == "earlier_agent":
            file = ROOT / study / "test/agent/predictions.json"
        if k == "LR":
            if study == PRIMARY:
                file = ROOT / study / "test/controls/LR/predictions.json"
            else:
                from composition_cases import old
                from scoped_policy import files

                file = ((old.ROOT / study / "test/controls/LR/predictions.json")
                        if study == "grouped" else files(EXP, study, "test")[1]["LR"])
        rankings[k] = match(file, blind)
        if digest(rankings[k]) != signature["rankings"][k]:
            raise ValueError("different rankings")
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    if plan(rows) != plan(blind) or digest([(r.cid, r.herbs) for r in rows]) != report["targets"]:
        raise ValueError("incorrect evaluation rows")
    scores = np.array([[len(set(rankings[k][c.key][:5]) & set(c.herbs))/5 for k in ARMS] for c in rows])
    for k, score in zip(ARMS, scores.mean(0), strict=True):
        if abs(score-report["scores"][k]["p5"]) > 1e-10:
            raise ValueError("metric changed")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    return groups, scores, masks


def summarize(parts):
    rows = [key for groups, _, _ in parts for key in groups]
    scores = np.vstack([s for _, s, _ in parts])
    result = {}
    for name in FILTERS:
        include = np.hstack([m[name] for _, _, m in parts])
        groups = [g for g, ok in zip(rows, include, strict=True) if ok]
        current = scores[include]
        if not len(current):
            raise ValueError("no eligible examples")
        diff = current[:, :1]-current[:, 1:]
        ci = paired_ci(groups, diff, repeats=10000)
        result[name] = {"n": len(current), "groups": len(set(groups)),
                        "p5": dict(zip(ARMS, current.mean(0).tolist(), strict=True)),
                        "differences": {k: {"delta": float(d), "ci95": limits.tolist()}
                                        for k, d, limits in zip(ARMS[1:], diff.mean(0), ci, strict=True)}}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=REPORT)
    docs = p.parse_args().docs
    signed, report = [read_json(docs / (k+".json")) for k in ("submitted", "scores")]
    if report["submitted"] != digest(signed):
        raise ValueError("incorrect evaluation")
    output = {"scores": digest(report), "threshold": .8, "repeats": 10000}
    folds = []
    for study in STUDIES:
        audit = report["hba"]["runs"][study] if study.isdigit() else report[study]
        part = get(study, signed["studies"][study], audit)
        if study.isdigit():
            folds.append(part)
        else:
            output[study] = summarize([part])
        print(study, [int(v.sum()) for v in part[2].values()], flush=True)
    output["hba"] = summarize(folds)
    freeze(docs / "sensitivity.json", output)


if __name__ == "__main__":
    main()
