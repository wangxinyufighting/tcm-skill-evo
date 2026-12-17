"""Freeze all blind submissions before reading any expert or held-out PTM answer."""
from __future__ import annotations

import argparse
import csv
import io
import re
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from check_clinic import aggregate, metrics, verify
from replay_apprentice import Replay
from report_folio import paired, reference_forecasts, reveal
from study_clinic import ROOT

from tcm_evo.apprentice import cases
from tcm_evo.clinic import (
    corpus,
    course,
    indexed,
    method,
    readback,
    scoring,
    sitting,
    tutorial,
)
from tcm_evo.folio import reading
from tcm_evo.io import atomic_text, digest, read_json

REPORTS = Path("docs/clinic")
ARMS = {"exam": course.ARM, "ptm": ("blank", "indexed")}
OUTCOMES = {"exam": ("sy_f1", "law_f1", "joint", "rx_f1", "group_f1"),
            "ptm": ("p5", "f5", "f10", "multi_p5", "rx_f1")}


def grams(s):
    core = re.sub("[^一-鿿]", "", s)
    return {core[i:i+5] for i in range(len(core)-4)}


def overlap():
    a = [grams(case["trajectory"][0]["本轮病例"]) for case in corpus.source("train")]
    flags = {}
    for i, d in enumerate(corpus.source("exam"), 1):
        b = grams(d["instruction"])
        high = max(len(b & x)/max(1, min(len(x), len(b))) for x in a)
        if high >= 0.5:
            flags[str(i)] = high
            if corpus.held_out(i):
                raise ValueError("shared clinic records")
    return flags


def lineage(root):
    train, _ = corpus.panel("train")
    book, archive, log = course.lesson(root, train, Replay)
    with closing(Replay(root / "readback.sqlite")) as model:
        revised, trace = readback.study(root, train, model)
    with closing(Replay(root / "indexed.sqlite")) as model:
        fixed, edits = indexed.recover(root, train, archive, revised, trace, model)
    with closing(Replay(root / "method.sqlite")) as model:
        guide, abstracts = method.study(root, train, model)
    roll = [{"n": t["round"], "action": t["action"], "errors": [a["errors"] for a in t["history"]],
             "before": t["before"], "after": t["after"], "seal": t["seal"]} for t in log]
    choices = [{"n": t["round"], "changed": t.get("write"), "earlier": t.get("past"),
                "errors": [a["errors"] for a in t["choice"]+t.get("writing", [])]} for t in trace]
    repairs = [{"n": t["round"], "added": t["added"], "errors": [a["errors"] for a in t["steps"]]}
               for t in edits]
    history = {"main": roll, "readback": choices, "index": repairs,
               "active": [len(book), len(revised), len(fixed)], "ids": sorted(fixed),
               "books": [digest(b) for b in (book, revised, fixed)],
               "guide": digest(guide), "guide_updates": sum(not d["log"][-1]["errors"] for d in abstracts),
               "logs": [digest(t) for t in (log, trace, edits, abstracts)]}
    return history


def prepare(root, source, subject):
    if subject == "exam":
        rows, menu = corpus.panel("exam")
        unique, indices = rows, list(range(len(rows)))
        inputs, peers, receipt = digest(menu), {}, {}
    else:
        rows, unique, indices = course.projection(source)
        menu = {}
        inputs = digest(read_json(source / "exp/inputs/audit.json"))
        peers, receipt = reference_forecasts(source, rows)
    seals, forecasts = {}, {}
    for arm in ARMS[subject]:
        folder = root / subject / arm
        if not (folder / "receipt.json").exists():
            raise ValueError("unfinished "+subject+"/"+arm)
        seal = course.run(root, subject, arm, None, Replay, source)
        output = corpus.verify(folder, unique, seal)["answers"]
        forecasts[arm] = [output[i] for i in indices]
        seals[arm] = seal
    trial = {"subject": subject, "n": len(rows), "unique": len(unique), "input": inputs,
             "conditions": list(forecasts)+list(peers), "baseline": receipt, "seals": seals,
             "observations": digest([r.to_dict() for r in rows]), "order": digest(indices),
             "history": digest(lineage(root)), "code": reading.bundle(
                 [Path(x.__file__) for x in (corpus, sitting, tutorial, readback, course, indexed, scoring, method)]
                 +[Path(__file__), Path(__file__).with_name("check_clinic.py"), Path(__file__).with_name("report_folio.py")])}
    return trial, rows, menu, forecasts, peers


def freeze(root, source, subject, reports):
    cases.freeze(reports / "learning.json", lineage(root))
    cases.freeze(reports / "overlap.json", overlap())
    trial, *_ = prepare(root, source, subject)
    cases.freeze(reports / subject / "submission.json", trial)
    print("sealed", subject, trial["n"], digest(trial))


def counts(source, subject, trial, rows, menu, pred, peers):
    if subject == "exam":
        test = corpus.source("exam")
        references = [scoring.annotated(test[int(r.cid[1:])-1], menu[r.cid]) for r in rows]
        ids = list(range(len(rows)))
        data = {k: [scoring.exam_counts(p, r) for p, r in zip(v, references, strict=True)]
                for k, v in pred.items()}
    else:
        answers, groups, mult, _ = reveal(source, rows, {**trial, "rows": [r.cid for r in rows]})
        index = {k: i for i, k in enumerate(dict.fromkeys(groups))}
        ids = [index[k] for k in groups]
        data = {}
        for k, values in {**pred, **peers}.items():
            data[k] = [scoring.ptm_counts(sitting.meds(p) if k in pred else p, y, mult[g],
                                          p if k in pred else None)
                       for p, y, g in zip(values, answers, groups, strict=True)]
    for values in data.values():
        for cid, row in zip(ids, values, strict=True):
            row["cluster"] = cid
    return data


def compare(rows, controls, outcomes):
    comps = {}
    a = [metrics(row) for row in rows]
    for key, baseline in controls.items():
        comp = {}
        b = [metrics(row) for row in baseline]
        for outcome in outcomes:
            kept = [i for i, x in enumerate(a) if outcome in x and outcome in b[i]]
            if not kept:
                continue
            d = np.asarray([a[i][outcome]-b[i][outcome] for i in kept])
            ci = paired(d, [rows[i]["cluster"] for i in kept])
            if "valid" in b[0]:
                ok = np.asarray([bool(a[i]["valid"] and b[i]["valid"]) for i in kept])
                ci["both"] = int(ok.sum())
                ci["paired_valid_difference"] = float(d[ok].mean()) if ok.any() else None
            comp[outcome] = ci
        comps[key] = comp
    return comps


def save_table(path, data):
    fields = sorted({key for values in data.values() for d in values for key in d})
    text = io.StringIO()
    w = csv.DictWriter(text, ["method", "row", *fields], lineterminator="\n")
    w.writeheader()
    for name, values in data.items():
        for j, row in enumerate(values, 1):
            w.writerow({"method": name, "row": j, **row})
    raw = text.getvalue()
    if path.exists() and path.read_text(encoding="utf-8") != raw:
        raise ValueError("changed counts")
    if not path.exists():
        atomic_text(path, raw)
    return digest(raw)


def score(root, source, subject, reports):
    folder = reports / subject
    trial = read_json(folder / "submission.json")
    bound, *rest = prepare(root, source, subject)
    if bound != trial or digest(read_json(reports / "learning.json")) != trial["history"]:
        raise ValueError("uncommitted trial")
    data = counts(source, subject, trial, *rest)
    arms = ("indexed", "final", "revised", "early", "guide") if subject == "exam" else ("indexed",)
    comparisons = {arm: compare(data[arm], {k: v for k, v in data.items() if k != arm},
                                OUTCOMES[subject]) for arm in arms}
    result = {"input": digest(trial), "counts": save_table(folder / "counts.csv", data),
              "measures": {k: aggregate(v) for k, v in data.items()}, "paired": comparisons}
    cases.freeze(folder / "results.json", result)
    verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    parser.add_argument("subject", choices=["exam", "ptm"])
    parser.add_argument("--source", type=Path, default=course.ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    (score if args.stage == "score" else freeze)(args.out, args.source, args.subject, args.reports)
