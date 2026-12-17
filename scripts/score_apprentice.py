"""Score reproduction of herb sets and, independently, the two expert concept tasks."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from freeze_apprentice import snapshot

from tcm_evo.apprentice import cases, concepts, consult
from tcm_evo.io import digest, read_json


def outcomes(predictions, y):
    result = []
    for record, actual in zip(predictions, y, strict=True):
        guessed = set(consult.herbs(record))
        overlap = len(guessed.intersection(actual))
        result.append([overlap/max(1, len(guessed)), overlap/len(actual),
                       2*overlap/(len(actual)+len(guessed)), len(guessed)])
    return np.asarray(result)


def compare(predictions, y):
    n = len(y)
    arrays, scores, comparisons = {}, {}, {}
    for k, pred in predictions.items():
        raw = outcomes(pred, y)
        used = [c["编号"] for v in pred if v["ok"] for c in v["辨证立法"]["采用"]]
        arrays[k] = raw[:, 2]
        scores[k] = {**dict(zip(("precision", "recall", "f1", "size"), raw.mean(0).tolist(), strict=True)),
                     "valid": sum(p["ok"] for p in pred), "cards": dict(Counter(used)),
                     "applied": sum(p["ok"] and bool(p["辨证立法"]["采用"]) for p in pred)}
    full = predictions["notebook"]
    draws = np.random.default_rng(42).integers(0, n, (10000, n))
    for k, other in predictions.items():
        if k == "notebook":
            continue
        delta = arrays["notebook"]-arrays[k]
        both = np.asarray([a["ok"] and b["ok"] for a, b in zip(full, other, strict=True)])
        changed = sum(set(consult.herbs(a)) != set(consult.herbs(b))
                      for a, b in zip(full, other, strict=True) if a["ok"] and b["ok"])
        comparisons[k] = {"delta": float(delta.mean()), "wins": int((delta > 0).sum()),
                          "losses": int((delta < 0).sum()), "changed_valid": changed,
                          "ci95": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
                          "both_valid": int(both.sum()),
                          "valid_only": float(delta[both].mean()) if both.any() else None}
    use = []
    for i, a in enumerate(full):
        same = predictions["principle"][i]
        if a["辨证立法"] != same["辨证立法"]:
            raise ValueError("principle intervention changed the diagnosis")
        if a["ok"] and a["辨证立法"]["采用"]:
            use.append({"row": i+1, "notes": a["辨证立法"]["采用"], "pattern": a["辨证立法"]["证候"],
                        "principle": a["辨证立法"]["治法"], "effect": a["组方遣药"]["经验影响"],
                        "formula_changed": set(consult.herbs(same)) != set(consult.herbs(a)),
                        "valid_control": same["ok"]})
    return {"n": n, "measures": scores, "comparisons": comparisons, "application": use}


def quiz_scores(base, signed):
    original = concepts.score(base, signed["quiz"])
    outputs = read_json(base / "concepts/sealed.json")["outputs"]
    outputs["defended"] = read_json(base / "defense/quiz.json")["predictions"]
    rows = [v for v in concepts.data(base) if concepts.project(v) is not None]
    result = {}
    for name, answers in outputs.items():
        record = {"valid": sum(a["ok"] for a in answers),
                  "use": sum(bool(a["data"]["采用"]) for a in answers if a["ok"])}
        for k, label in concepts.TASKS.items():
            values = []
            for row, answer in zip(rows, answers, strict=True):
                ref = set(re.findall("[A-J]", row["Answers of TCM "+label]))
                guess = set(answer["data"][k]) if answer["ok"] else set()
                values.append(2*len(guess.intersection(ref))/(len(guess)+len(ref)))
            record[k] = {"f1": sum(values)/len(values), "exact": values.count(1.)}
        if name in original and record != original[name]:
            raise ValueError("expert concept recount failed")
        result[name] = record
    return result


def score(base):
    book, signed = snapshot(base)
    if (read_json(cases.DOCS / "submission.json") != signed or read_json(cases.DOCS / "book.json") != book):
        raise ValueError("expected the exact pre-scoring record")
    _, dev = cases.cohort()
    y, predictions = cases.reveal(base / "assessment", dev, signed["ptm"]["receipt"])
    ref, defended = cases.reveal(base / "defense", dev, signed["defense"]["dev"])
    if y != ref:
        raise ValueError("unmatched descriptions")
    predictions.update(defended)
    result = {"submission": digest(signed), "ptm": compare(predictions, y),
              "quiz": quiz_scores(base, signed)}
    cases.freeze(cases.DOCS / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.out)
    print({k: (round(v["f1"], 4), v["valid"], v["applied"]) for k, v in result["ptm"]["measures"].items()})
    print(result["quiz"])
