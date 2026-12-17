"""Post-submission audit of literal coverage, invented citations and paired changes."""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import _bootstrap  # noqa: F401
from check_clinic import metrics, verify
from replay_apprentice import Replay
from report_clinic import REPORTS, prepare
from study_clinic import ROOT

from tcm_evo.apprentice import cases
from tcm_evo.clinic import corpus, course, sitting
from tcm_evo.io import digest, read_json


def cues(value):
    return value.split("、") if isinstance(value, str) else value


def coverage(rows, sets):
    hits = [max(sum(term in r.text for term in set(s)) for s in sets) for r in rows]
    return {str(k): sum(v >= k for v in hits) for k in (1, 2, 3)}, hits


def citations(values, library):
    flags = Counter()
    trace = Counter()
    for pred in values:
        if not pred["ok"]:
            continue
        reported = pred["answer"]["借鉴"]
        cited = set(re.findall(r"(?<![A-Za-z])D[0-9]{2,}(?!\d)", reported))
        if cited:
            flags["any_D"] += 1
            trace.update(cited)
        if cited-set(library):
            flags["unavailable"] += 1
        if cited.intersection(library):
            flags["available"] += 1
        if reported.startswith("无"):
            continue
        flags["not_none"] += 1
        if cited and cited <= set(library):
            flags["known_only_not_none"] += 1
    return {"claims": dict(flags), "mentions": dict(trace)}


def summarize(items, forecast, mask, subject):
    good = [i for i in mask if items["indexed"][i]["valid"] and items["blank"][i]["valid"]]
    a, b = forecast["indexed"], forecast["blank"]
    result = {"n": len(mask), "both": len(good),
              "changed_sets": sum(set(sitting.meds(a[i])) != set(sitting.meds(b[i])) for i in good)}
    for key in (("sy_exact", "law_exact", "joint", "rx_f1") if subject == "exam" else ("p5", "rx_f1")):
        diff = [items["indexed"][i][key] - items["blank"][i][key] for i in good
                if key in items["indexed"][i]]
        result[key] = {"win": sum(v > 0 for v in diff), "loss": sum(v < 0 for v in diff),
                       "difference": mean(diff) if diff else None}
    return result


def audit(subject, root, source, reports):
    folder = reports/subject
    verify(folder)
    trial, rows, _, pred, _ = prepare(root, source, subject)
    if read_json(folder/"submission.json") != trial:
        raise ValueError("cohort changed")
    train, _ = corpus.panel("train")
    library = course.materials(root, "indexed", train, [rows[0]], Replay)[0]
    refs = [v[s] for v in library.values() for s in ("甲", "乙")]
    origins = Counter(t["案"] for t in refs)
    quote, literal = coverage(rows, [cues(t["引文"]) for t in refs])
    items = defaultdict(dict)
    with (folder/"counts.csv").open(encoding="utf8", newline="") as raw:
        for line in csv.DictReader(raw):
            arm = line.pop("method")
            i = int(line.pop("row"))-1
            items[arm][i] = metrics({k: int(v) for k, v in line.items() if v})
    masks = {"all": list(range(len(rows))), "two": [i for i, n in enumerate(literal) if n >= 2],
             "below_two": [i for i, n in enumerate(literal) if n < 2],
             "not_none": [i for i, p in enumerate(pred["indexed"]) if p["ok"]
                          and not p["answer"]["借鉴"].strip().startswith("无")]}
    stats = {"receipt": digest(trial), "origins": dict(origins), "n": len(rows),
             "cited_tokens": quote, "source_terms": coverage(rows, [cues(r.text) for r in train if r.cid in origins])[0],
             "training_terms": coverage(rows, [cues(r.text) for r in train])[0],
             "citations": citations(pred["indexed"], library),
             "comparisons": {name: summarize(items, pred, mask, subject) for name, mask in masks.items()},
             "pulse": sum("脉" in r.text for r in rows), "tongue": sum("舌" in r.text for r in rows)}
    if subject == "exam":
        stats["median_terms"] = median(len(cues(r.text)) for r in rows)
    cases.freeze(folder / "audit.json", stats)
    print(subject, stats["cited_tokens"], stats["citations"]["claims"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subject", choices=["exam", "ptm"])
    p.add_argument("--source", type=Path, default=course.ARCHIVE)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reports", type=Path, default=REPORTS)
    args = p.parse_args()
    audit(args.subject, args.out, args.source, args.reports)
