"""Isolate new reports, and distinguish explicit use from exposure without changing the frozen trial."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401
from freeze_apprentice import snapshot
from score_apprentice import outcomes, score

from tcm_evo.apprentice import cases, concepts, consult, stream
from tcm_evo.io import digest, read_json


def subset(deltas, indices):
    values = [float(deltas[i]) for i in indices]
    return {"n": len(values), "wins": sum(v > 0 for v in values), "losses": sum(v < 0 for v in values),
            "delta": mean(values) if values else None}


def contrasts(deltas, full, control, used):
    both = [i for i, (a, b) in enumerate(zip(full, control, strict=True)) if a["ok"] and b["ok"]]
    return {"paired": subset(deltas, both),
            "explicit": subset(deltas, [i for i in both if used(full[i])]),
            "no_explicit_use": subset(deltas, [i for i in both if not used(full[i])]),
            "other_rows": subset(deltas, [i for i in range(len(full)) if i not in both])}


def concept_audit(root):
    output = read_json(root / "concepts/sealed.json")["outputs"]
    output["defended"] = read_json(root / "defense/quiz.json")["predictions"]
    source = [r for r in concepts.data(root) if concepts.project(r) is not None]
    report = {}
    for task, label in concepts.TASKS.items():
        ref = [set(re.findall("[A-J]", r["Answers of TCM "+label])) for r in source]

        def values(method, key=task, gold=ref):
            result = []
            for pred, actual in zip(output[method], gold, strict=True):
                names = set(pred["data"][key]) if pred["ok"] else set()
                result.append(2*len(names & actual)/(len(names)+len(actual)))
            return result

        report[task] = {}
        for method in ("notebook", "defended"):
            diffs = [a-b for a, b in zip(values(method), values("blank"), strict=True)]
            report[task][method] = contrasts(diffs, output[method], output["blank"],
                                              lambda a: bool(a["data"]["采用"]))
    return report


def evidence_audit(root):
    _, history, _ = stream.learn(cases.cohort()[0], None, root / "lessons")
    sources = {f"A{i:02d}": p for i, p in enumerate(history, 1)}
    review = read_json(root / "defense/review.json")
    failures = []
    for key, attempts in review["logs"].items():
        for i, attempt in enumerate(attempts, 1):
            note = attempt.get("proposal")
            if not attempt["errors"] or not isinstance(note, dict):
                continue
            diff = note.get("加减取舍")
            if not isinstance(diff, dict):
                continue
            a, b, h = (diff.get(k) for k in ("见于", "未见于", "药名"))
            if not isinstance(a, str) or not isinstance(b, str) or a not in sources or b not in sources:
                continue
            pos = [v[0] for v in note.get("支持") or [] if isinstance(v, list) and v]
            failures.append({"id": key, "attempt": i, "errors": attempt["errors"], "supports": pos,
                             "difference": [a, b, h], "within_support": a in pos and b in pos,
                             "observed": h in sources[a]["herbs"] and h not in sources[b]["herbs"]})
    return failures


def audit(root, result):
    _, signed = snapshot(root)
    if result["submission"] != digest(signed):
        raise ValueError("different submission")
    dev = cases.cohort()[1]
    actual, predictions = cases.reveal(root / "assessment", dev, signed["ptm"]["receipt"])
    full = predictions["notebook"]
    used = [i for i, item in enumerate(full) if item["ok"] and item["辨证立法"]["采用"]]
    scores = {k: outcomes(pred, actual)[:, 2] for k, pred in predictions.items()}
    report = {}
    for name in ("blank", "rag", "principle"):
        delta = scores["notebook"]-scores[name]
        report[name] = contrasts(delta, full, predictions[name], lambda a: bool(a["辨证立法"]["采用"]))
        report[name]["explicit_rows"] = [
            {"row": i+1, "delta": float(delta[i]), "control_valid": predictions[name][i]["ok"]}
            for i in used]
    changes = [i+1 for i, (a, b) in enumerate(zip(full, predictions["principle"], strict=True))
               if set(consult.herbs(a)) != set(consult.herbs(b))]
    errors = {k: dict(Counter(p["error"] for p in v if not p["ok"])) for k, v in predictions.items()}
    return {"results": digest(result), "ptm": report, "changed_after_masking": changes,
            "invalid": errors, "concepts_vs_blank": concept_audit(root),
            "rejected_contrasts": evidence_audit(root)}


def report(stage, root, destination):
    previous = cases.DOCS
    try:
        cases.DOCS = destination
        if stage == "freeze":
            book, signed = snapshot(root)
            cases.freeze(destination / "book.json", book)
            cases.freeze(destination / "submission.json", signed)
            print("submission", digest(signed))
        elif stage == "score":
            result = score(root)
            extra = audit(root, result)
            cases.freeze(destination / "audit.json", extra)
            print("results", digest(result), "audit", digest(extra))
        else:
            raise ValueError("unexpected stage")
    finally:
        cases.DOCS = previous


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    args = p.parse_args()
    report(args.stage, args.out, args.reports)
