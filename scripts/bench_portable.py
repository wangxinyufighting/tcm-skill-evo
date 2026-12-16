"""Bench a frozen program on two evidence histories. No prompts or training on the destination."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_procedure as parent
import numpy as np
import portable_inputs as inputs
from bench_feedback import DOCS as ABLATIONS
from bench_readings import comparison_files
from compare_case_skills import match
from hba_cases import freeze
from portable_inputs import DOCS, EXP, OLD, ROOT, SOURCES, exercise
from scoped_policy import ids_to_names

from tcm_evo.caseskills import moment_rules, moments, motifs, readings, slot_edits
from tcm_evo.caseskills import procedure_memory as mem
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

REFERENCE = OLD.parent / "unmapped_unmapped/comparison.json"


def cards():
    prior = read_json(parent.DOCS / "lock.json")
    other = read_json(ABLATIONS / "lock.json")
    if digest(prior) != other["parent"] or digest(other) != read_json(ABLATIONS / "submitted.json")["lock"]:
        raise ValueError("unbound source programs")
    result = parent.plans(prior["studies"]["sdpr"]["read"])
    for name, version in other["studies"]["sdpr"]["read"].items():
        result[name] = version["programs"][version["decisions"][-1]["selected"]]
    return result


def policy():
    files = [Path(__file__), Path(__file__).with_name("eval_portable.py"),
             *[Path(m.__file__) for m in (inputs, mem, moment_rules, moments, motifs, readings, slot_edits, parent)]]
    return {"programs": cards(), "source": {f.name: digest(f.read_text(encoding="utf8")) for f in files},
            "books": {k: read_json(ROOT / k / "inputs.json") for k in SOURCES},
            "primary": "pooled agent vs local reader and source grid, per-row P@5",
            "secondary": "size, growth, transfer, interventions, non-skill, retrieval and supervised controls",
            "bootstrap": 10000, "cohort": digest(read_json(OLD)), "reference": digest(read_json(REFERENCE))}


def benchmark(rows):
    original = read_json(REFERENCE)
    files = comparison_files(EXP, "unmapped", "unmapped")
    files["reader"] = EXP / "readings/unmapped/unmapped/reader/predictions.json"
    result = {}
    for name, file in files.items():
        predicted = match(file, rows)
        if digest(predicted) != original["rankings"][name]:
            raise ValueError("changed reference output")
        result[name] = predicted
    return result


def predict(rows, bank, programs):
    if any(c.target or c.cues for c in rows) or len(rows) != len(bank["id"]):
        raise ValueError("expected only held-out text")
    needed = {v["default"] for v in programs.values()} | {
        k for v in programs.values() for k in v["exceptions"].values()}
    outputs = {k: moment_rules.rank(bank, mem.menu("read")[k]) for k in sorted(needed)}
    masks = moment_rules.bands(bank)
    if not np.all(np.sum(list(masks.values()), axis=0) == 1):
        raise ValueError("incomplete or overlapping dispatch")
    return {k: ids_to_names(rows, mem.execute(outputs, masks, card), bank["invalid"]) for k, card in programs.items()}


def load_bank(rows, source, lock):
    info = lock["books"][source]
    if info["inputs"] != digest(plan(rows)):
        raise ValueError("different cases")
    bank = {}
    for filename in ("signals.npz", "moments.npz"):
        with np.load(ROOT / source / filename, allow_pickle=False) as f:
            bank.update(f)
    if info["hashes"] != {k: array_hash(v) for k, v in bank.items()}:
        raise ValueError("changed features")
    return bank


def collect(rows, lock):
    if any(r.target for r in rows):
        raise ValueError("targets must stay sealed")
    predictions = benchmark(rows)
    for source in SOURCES:
        for arm in lock["programs"]:
            path = ROOT / source / arm / "predictions.json"
            if read_json(path)["metadata"] != {"arm": arm, "source": source, "policy": digest(lock)}:
                raise ValueError("unbound forecast")
            predictions[source+"_"+arm] = match(path, rows)
    return predictions, {"policy": digest(lock), "plan": digest(plan(rows)),
                         "rankings": {k: digest(v) for k, v in predictions.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    original, extra, rows = exercise()
    lock = policy()
    freeze(a.docs / "lock.json", lock)
    for source in SOURCES:
        n = len(original)+(len(extra) if source == "pooled" else 0)
        if lock["books"][source]["train"] != n:
            raise ValueError("different history")
        bank = load_bank(rows, source, lock)
        predictions = predict(rows, bank, lock["programs"])
        for arm, ranks in predictions.items():
            publish(ROOT / source / arm, rows, ranks, score=False, source=source, arm=arm, policy=digest(lock))
        print(source, n, len(rows), {k: int(m.sum()) for k, m in moment_rules.bands(bank).items()}, flush=True)
    _, signed = collect(rows, lock)
    freeze(a.docs / "submitted.json", signed)
    print("verified", len(signed["rankings"]), signed["policy"])


if __name__ == "__main__":
    main()
