"""Separate system gains into within-ID case matching and marginal label choice for fixed submissions."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_bridge import controls
from bench_renewal import collect
from case_specificity import TASKS, allocation, analyze
from compare_case_skills import paired_ci
from eval_motifs import labels
from renewal_inputs import DOCS, freeze, test_inputs

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

NAMES = ("matched", "shuffle", "specific")
BASELINES = ("LR_plus", "kNN50_plus")
SDPR = ("SDPR", "SMGCN42", "DeepSeek", "RAG", "RAG_plus", "LR", "MLkNN")


def prepare(study, source, ref, lock):
    _, rows, _, repeated = test_inputs(study)
    policy, signed = collect(study, rows, lock)
    if signed != source:
        raise ValueError("different submission")
    methods = {m: policy[m] for m in ("agent", "prior", "online", "grid", "restart", "hidden")}
    baseline = controls(study, rows)
    for k in BASELINES + (SDPR if study == "sdpr" else ()):
        if digest(baseline[k]) != ref["rankings"][k]:
            raise ValueError("cross-study mismatch")
        methods[k] = baseline[k]
    return {k: allocation(rows, v, repeated)["all"] for k, v in methods.items()}


def scores(views, rows):
    names = [g["cue"] for g in views["agent"] for _ in g["ix"]]
    layout = [(g["cue"], g["ix"]) for g in views["agent"]]
    data = {}
    for name, blocks in views.items():
        if layout != [(g["cue"], g["ix"]) for g in blocks]:
            raise ValueError("not paired")
        hits = np.vstack([analyze(g, rows, 5) for g in blocks])/5
        data[name] = np.column_stack((hits[:, :2], hits[:, 0]-hits[:, 1]))
    return names, data


def summarize(parts):
    groups = [g for keys, _ in parts for g in keys]
    result = {}
    for name in parts[0][1]:
        m = np.vstack([a[name] for _, a in parts])
        measures = dict(zip(NAMES, m.mean(0).tolist(), strict=True))
        if name != "agent":
            delta = np.vstack([a["agent"]-a[name] for _, a in parts])
            ci = paired_ci(groups, delta)
            measures["advantage"] = {k: {"delta": float(delta[:, j].mean()), "ci95": ci[j].tolist()}
                                     for j, k in enumerate(NAMES)}
        result[name] = measures
    return {"n": len(groups), "clusters": len(set(groups)), "arms": result}


def main():
    anchor, lock = [read_json(DOCS / f"{name}.json") for name in ("submitted", "lock")]
    other = read_json(DOCS.parent / "register/submitted.json")
    spec = read_json(DOCS / "matched.json")
    if spec["source"] != digest(anchor) or anchor["lock"] != digest(lock):
        raise ValueError("wrong forecast")
    report = {"source": digest(spec), "baselines": digest(other), "code": digest(Path(__file__).read_text(encoding="utf8")),
              "inputs": {}}
    pooled = []
    for s in TASKS:
        data = prepare(s, anchor["studies"][s], other["studies"][s], lock)
        report["inputs"][s] = {k: digest([b["rankings"] for b in v]) for k, v in data.items()}
        rows = labels(s)
        if digest(plan(rows)) != anchor["studies"][s]["plan"]:
            raise ValueError("different inputs")
        primary = read_json(DOCS / "scores.json")
        ref = primary["hba"]["runs"][s] if s.isdigit() else primary[s]
        if digest([(r.cid, r.herbs) for r in rows]) != ref["targets"]:
            raise ValueError("different labels")
        item = scores(data, rows)
        if s == "sdpr":
            report[s] = summarize([item])
        else:
            pooled.append(item)
    report["hba"] = summarize(pooled)
    freeze(DOCS / "controls.json", report)
    print(report["hba"]["arms"]["LR_plus"])


if __name__ == "__main__":
    main()
