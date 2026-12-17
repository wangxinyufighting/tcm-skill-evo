"""Recount the public aggregate from per-record sufficient statistics, without third-party packages."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401


def digest(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
                           + "\n").encode("utf-8")).hexdigest()


def metrics(row):
    result = {}
    if "valid" in row:
        result.update(valid=row["valid"], use=row["use"])
        if row["valid"] not in (0, 1) or not 0 <= row["use"] <= row["valid"]:
            raise ValueError("bad response status")
    for name in ("rx", "sy", "law", "group"):
        if name+"_hit" not in row:
            continue
        h, a, b = (row[name+"_"+t] for t in ("hit", "n", "ref"))
        if not 0 <= h <= min(a, b) or (not row["valid"] and a):
            raise ValueError("impossible number of matches")
        if b:
            result[name+"_f1"] = 2*h/(a+b)
            if name in ("sy", "law"):
                result[name+"_exact"] = int(h == a == b)
    if "sy_exact" in result:
        result["joint"] = result["sy_exact"] * result["law_exact"]
    for k in (5, 10):
        for pre, field, size in (("", "q", "rx_ref"), ("multi_", "m", "n"+str(k))):
            if field+str(k) not in row:
                continue
            h, n = row[field+str(k)], row[size]
            if not 0 <= h <= min(k, n) or h > row.get("rx_n", k) or not row.get("valid", 1) and h:
                raise ValueError("impossible top-k count")
            if n:
                result.update({f"{pre}p{k}": h/k, f"{pre}f{k}": 2*h/(k+n)})
    return result


def aggregate(items):
    out = defaultdict(list)
    for row in items:
        for key, v in metrics(row).items():
            out[key].append(v)
    return {k: {"n": len(v), "mean": mean(v), "total": sum(v)} for k, v in out.items()}


def verify(folder):
    def load(name):
        return json.loads((folder / name).read_bytes())

    log = load("submission.json")
    result = load("results.json")
    raw = (folder / "counts.csv").read_text(encoding="utf-8")
    if result["input"] != digest(log) or result["counts"] != digest(raw):
        raise ValueError("submission or counts changed")
    data, alignment = defaultdict(dict), {}
    for entry in csv.DictReader(io.StringIO(raw)):
        method, i = entry.pop("method"), int(entry.pop("row"))
        item = {k: int(v) for k, v in entry.items() if v}
        # The author protocol chooses a reference per method AND per K. Its size may
        # differ. Only the indexed row and its original denominator are common.
        profile = {k: v for k, v in item.items() if k.endswith("_ref") or k == "cluster"}
        if i in data[method] or alignment.setdefault(i, profile) != profile:
            raise ValueError("case group or denominator changed")
        data[method][i] = item
    if set(data) != set(log["conditions"]) or set(data) != set(result["measures"]):
        raise ValueError("condition missing")
    for name, rows in data.items():
        if sorted(rows) != list(range(1, log["n"]+1)):
            raise ValueError("missing cases")
        totals = aggregate(list(rows.values()))
        if totals != result["measures"][name]:
            raise ValueError("aggregate mismatch")
        for ctrl, values in result["paired"].get(name, {}).items():
            for key, report in values.items():
                diff = totals[key]["mean"] - result["measures"][ctrl][key]["mean"]
                if not math.isclose(diff, report["difference"], abs_tol=1e-12):
                    raise ValueError("different mean change")
    print(log["subject"], len(data), "conditions,", len(alignment), "records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("docs/clinic"))
    parser.add_argument("--subject", choices=["exam", "ptm", "all"], default="all")
    args = parser.parse_args()
    for task in (["exam", "ptm"] if args.subject == "all" else [args.subject]):
        verify(args.reports / task)
