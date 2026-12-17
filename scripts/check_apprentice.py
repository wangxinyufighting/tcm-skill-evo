"""Check published hashes and aggregate arithmetic without the model, cases or private caches."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.io import digest, read_json


def check(root):
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    book, signed, result, audit, study, edition = (
        read_json(root / (stem+".json")) for stem in
        ("book", "submission", "results", "audit", "study", "edition"))
    require(signed["book"] == digest(book) and book["state"] == signed["ptm"]["state"], "book")
    require(result["submission"] == study["base"] == digest(signed), "submission")
    require(audit["results"] == digest(result), "results")
    require(edition["study"] == digest(study), "follow-up")
    hashes = {**signed["code"], **signed["defense"]["code"], "exam.py": signed["ptm"]["code"],
              "concepts.py": signed["quiz"]["code"], "reread.py": study["code"],
              "edit_apprentice.py": edition["code"]}
    for name, expected in hashes.items():
        base = "scripts" if name.endswith("_apprentice.py") else "src/tcm_evo/apprentice"
        require(expected == digest((Path(base)/name).read_text(encoding="utf8")), name)
    require(sum(v["n"] for v in book["course"]) == book["cases"] == study["rounds"][0]["read"], "course")
    n = signed["ptm"]["n"]
    rows = result["ptm"]
    require(n == rows["n"] and n > 0, "PTM count")
    metrics = rows["measures"]
    require(len(rows["application"]) == metrics["notebook"]["applied"], "application count")
    for name, record in rows["comparisons"].items():
        delta = metrics["notebook"]["f1"]-metrics[name]["f1"]
        require(math.isclose(delta, record["delta"], abs_tol=1e-12), name)
        if name in audit["ptm"]:
            split = audit["ptm"][name]
            groups = [split[k] for k in ("explicit", "no_explicit_use", "other_rows")]
            require(sum(g["n"] for g in groups) == n, "group totals")
            total = sum(g["n"]*(g["delta"] or 0.) for g in groups)
            require(math.isclose(total/n, delta, abs_tol=1e-12), "decomposition")
    require(all(0 <= v["use"] <= v["valid"] <= signed["quiz"]["n"] for v in result["quiz"].values()),
            "concept quiz")
    current = {}
    for stage in study["rounds"]:
        current.update(stage["changes"])
    for key, item in edition["audit"].items():
        require(item["prior"] == digest(current[key]), "editor source")
        if key in edition["active"]:
            require(edition["active"][key]["出处勘误"] == item["conflicts"], "correction record")
    print("Consistent summaries and", len(hashes), "source hashes. No case-level rescoring.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("docs/apprentice"))
    check(parser.parse_args().reports)
