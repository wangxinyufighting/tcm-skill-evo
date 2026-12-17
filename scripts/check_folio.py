"""Export de-identified sufficient counts and recount published PTM measures offline."""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401

from tcm_evo.io import atomic_text, digest, read_json

COLUMNS = ("method", "row", "group", "valid", "reference_size", "hits_5", "hits_10",
           "size", "hits_set", "best_hits_5", "best_size_5", "best_hits_10", "best_size_10")


def pack(source, book, root, reports):
    from report_folio import ARMS, reveal, submissions
    from review_folio import verify_review

    from tcm_evo.apprentice import cases
    from tcm_evo.folio import reading

    _, signed, rows, predictions, _ = submissions(source, book, root)
    if signed != read_json(reports / "submission.json"):
        raise ValueError("different original trial")
    check = read_json(reports / "review_submission.json")
    extra, _, _, proof = verify_review(root, book, rows, predictions["blank"])
    if proof != check["review"]:
        raise ValueError("unknown review")
    predictions.update(extra)
    for name, receipt in (("replicate", check["replicate"]["seal"]),
                          ("field", read_json(reports / "field_submission.json")["clinical"])):
        saved = read_json(root / "valid" / name / "sealed.json")
        if digest(saved) != receipt or saved["plan"] != [row.to_dict() for row in rows]:
            raise ValueError("unknown additional submission")
        predictions.update(saved["predictions"])
    y, groups, multiple, _ = reveal(source, rows, signed)
    by_key = {k: i+1 for i, k in enumerate(dict.fromkeys(groups))}
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    for name, records in sorted(predictions.items()):
        free = name in (*ARMS, "field", "replicate", "question", "consult")
        for i, (p, a, g) in enumerate(zip(records, y, groups, strict=True), 1):
            items = reading.herbs(p) if free else p
            row = [name, i, by_key[g], int(p["ok"]) if free else "", len(a)]
            row.extend(len(set(items[:k]) & set(a)) for k in (5, 10))
            row.extend([len(items), len(set(items) & set(a))] if free else ["", ""])
            for k in (5, 10):
                guesses = set(items[:k])
                best = max(multiple[g], key=lambda ref: len(guesses.intersection(ref)))
                row.extend([len(guesses.intersection(best)), len(best)])
            writer.writerow(row)
    output = reports / "counts.csv"
    if output.exists() and output.read_text(encoding="utf8") != text.getvalue():
        raise ValueError("different sufficient statistics")
    if not output.exists():
        atomic_text(output, text.getvalue())
    sequence = read_json(reports / "notebook.json")
    original = [key for batch in sequence["rounds"] for key in batch["source_ids"]]
    raw = [q["text"] for q in read_json(source / "exp/inputs/train.json").values() if re.search("[咳嗽]", q["text"])]
    cohorts = {"hist": [r["text"] for i in range(1, 5) for r in
                        read_json(root / f"lessons/{i}/sealed.json")["plan"]],
               "sdpr_train": raw, "dev": [row.text for row in rows]}
    if len(original) != len(cohorts["hist"]):
        raise ValueError("unmatched curriculum")
    terms = ("脉", "痰|涎", "无痰", "痰黄|黄痰", "食|纳|饥", "寒热", "咽|喉", "汗", "久", "肺热|痰热|虚劳|风寒|风热")
    profile = {k: {"n": len(v), **{t: sum(bool(re.search(t, s)) for s in v) for t in terms}}
               for k, v in cohorts.items()}
    cases.freeze(reports / "sources.json", {"counts": digest(text.getvalue()), "profiles": profile})


def recount(row):
    values = {}
    size = int(row["reference_size"])
    if row["valid"] != "":
        values["valid"] = int(row["valid"])
        values["set_f1"] = 2*int(row["hits_set"])/(int(row["size"])+size)
    for k in (5, 10):
        for pre, field, n in (("", "hits_", size), ("multi_", "best_hits_", int(row[f"best_size_{k}"]))):
            h = int(row[field+str(k)])
            if not 0 <= h <= min(n, k) or n <= 0 or (row["valid"] == "0" and h):
                raise ValueError("invalid count")
            values[pre+"p"+str(k)] = h/k
            values[pre+"r"+str(k)] = h/n
            values[pre+"f"+str(k)] = 2*h/(k+n)
    return values


def check(reports):
    def data(name):
        return read_json(reports / (name+".json"))

    first, review, last = (data(k) for k in ("submission", "review_submission", "field_submission"))
    base, diag, field = (data(k) for k in ("results", "diagnostics", "field_result"))
    if (first["book"] != digest(data("notebook")) or last["study"] != digest(data("field_study"))
            or base["submission"] != digest(first) or review["previous"] != digest(first)
            or last["original"] != digest(first) or diag["submission"] != digest(review)
            or field["submission"] != digest(last)):
        raise ValueError("different manifests")
    targets = {**base["ptm"]["measures"], **diag["measures"], "field": field["measures"]}
    raw = (reports / "counts.csv").read_text(encoding="utf8")
    if digest(raw) != data("sources")["counts"]:
        raise ValueError("counts changed")
    by_method = defaultdict(dict)
    expected = {}
    for row in csv.DictReader(io.StringIO(raw)):
        i, key = int(row["row"]), row["method"]
        profile = row["group"], row["reference_size"]
        if i in by_method[key] or expected.setdefault(i, profile) != profile:
            raise ValueError("different cohort or duplicate row")
        by_method[key][i] = recount(row)
    if set(by_method) != set(targets) or len({v[0] for v in expected.values()}) != base["ptm"]["symptom_groups"]:
        raise ValueError("different groups")
    for name, rows in by_method.items():
        if set(rows) != set(range(1, len(first["rows"])+1)):
            raise ValueError("wrong row count")
        for report in (base["ptm"]["measures"], diag["measures"], {"field": field["measures"]}):
            if name not in report:
                continue
            for metric in rows[1].keys() & report[name].keys():
                aggregate = sum if metric == "valid" else mean
                if not math.isclose(aggregate(r[metric] for r in rows.values()), report[name][metric], abs_tol=1e-12):
                    raise ValueError(f"different {name} {metric}")
    print("Recounted", len(by_method), "arms on", len(expected), "records. Concept labels not included.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("docs/folio"))
    p.add_argument("--out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--book", type=Path)
    args = p.parse_args()
    if args.out or args.book or args.source:
        if not (args.out and args.book and args.source):
            p.error("provide --out, --book and --source together to export")
        pack(args.source, args.book, args.out, args.reports)
    check(args.reports)
