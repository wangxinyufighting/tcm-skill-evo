"""Exploratory error decomposition using only the published blind comparison counts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401
from check_clinic import verify


def exact(row, keys):
    return all(row[k+"_hit"] == row[k+"_n"] == row[k+"_ref"] for k in keys)


def change(pairs, keys):
    losses = [(a, b) for a, b in pairs if exact(a, keys) and not exact(b, keys)]
    extra_only = sum(all(b[k+"_ref"] == b[k+"_hit"] for k in keys) for _, b in losses)
    return {"loss": len(losses), "only_added": extra_only,
            "gain": sum(not exact(a, keys) and exact(b, keys) for a, b in pairs)}


def compare(rows, name):
    pairs = [(r, rows[name][i]) for i, r in rows["blank"].items() if r["valid"] and rows[name][i]["valid"]]
    if not pairs:
        return {"both": 0}
    table = {k: change(pairs, v) for k, v in (("sy", ["sy"]), ("law", ["law"]), ("joint", ["sy", "law"]))}
    for key in ("sy", "law"):
        table[key]["mean_selected"] = [mean(p[j][key+"_n"] for p in pairs) for j in (0, 1)]
    use = [p for p in pairs if p[0]["rx_ref"]]
    table["rx"] = {"n": len(use)}
    if use:
        for stat, what in (("precision", "rx_n"), ("recall", "rx_ref")):
            table["rx"][stat] = [mean(p[j]["rx_hit"]/p[j][what] for p in use) for j in (0, 1)]
    return {"both": len(pairs), **table}


def report(folder):
    verify(folder)
    rows = defaultdict(dict)
    with (folder/"counts.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            method, index = row.pop("method"), int(row.pop("row"))
            rows[method][index] = {k: int(v) for k, v in row.items() if v}
    return {k: compare(rows, k) for k in rows if k != "blank"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exam", type=Path, default=Path("docs/clinic/exam"))
    args = p.parse_args()
    print(json.dumps(report(args.exam), ensure_ascii=False, indent=2))
