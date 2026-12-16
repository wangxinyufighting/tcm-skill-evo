"""Transfer the frozen SDPR reading program to cases with no PTM symptom keyword."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from bench_readings import paths
from eval_case_skills import draft_input
from hba_cases import freeze
from learn_readings import training
from learn_scoped import EXP

from tcm_evo.caseskills import moments, motifs, readings
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ROOT = EXP / "portability"
DOCS = Path("docs/case_skills/portability")
SOURCES = ("original", "pooled")
OLD = DOCS.parent / "readings/lock_unmapped.json"


def exercise():
    lock = read_json(OLD)
    first, later, a, b, _ = training(EXP)
    original, extra = first+later, a+b
    for k, rows in (("original", original), ("outside", extra)):
        if digest([(c.cid, c.key, c.herbs) for c in rows]) != lock[k]:
            raise ValueError("changed historical training labels or text")
    if read_json(EXP / "unmapped/audit.json") != lock["unmapped"]:
        raise ValueError("different held-out cohort")
    vocab = original[0].vocabulary
    queries = unmapped(EXP / "unmapped", vocab, "test", blind=True)
    if digest(plan(queries)) != lock["queries"]["unmapped"] or any(c.target or c.cues for c in queries):
        raise ValueError("unexpected input")
    past = extra+original
    verify_split(past, queries)
    if {text_key(r.text) for r in past}.intersection(c.group for c in queries):
        raise ValueError("overlapping indication")
    return original, extra, queries


def book_queries(rows):
    # The historical feature cache concatenates the three evaluation corpora.
    # Use the input-only JSON for the two unused prefixes and discard them after slicing.
    prefixes = []
    lock = read_json(OLD)
    for part in ("valid", "test"):
        inputs = read_json(EXP / "inputs" / (part+".json"))
        records = []
        for i in range(len(inputs)):
            cid = f"{part}_{i}"
            c = inputs[cid]
            records.append(Record(cid, part, tuple(c["cues"]), "", rows[0].vocabulary, c["text"]))
        if digest(plan(records)) != lock["queries"][part]:
            raise ValueError("changed cache offsets")
        prefixes.extend(records)
    return prefixes+rows


def prepare(original, extra, rows, source):
    if source not in SOURCES:
        raise ValueError("invalid source")
    history = original if source == "original" else extra+original
    verify_split(history, rows)
    if any(c.target for c in rows):
        raise ValueError("unsealed target")
    folder = ROOT / source
    texts = book_queries(rows)
    files = {"original_"+mode: readings.prepare(EXP / "readings/evaluation", source, history, texts, mode)
             for mode in readings.MODES}
    signals = readings.hydrate(files, slice(-len(rows), None))
    bare = draft_input(paths(EXP, "unmapped") / "bare/predictions.json", rows)
    if digest(bare) != read_json(OLD)["bare"]["unmapped"]:
        raise ValueError("changed zero-shot outputs")
    draft = readings.draft_terms(rows, bare, rows[0].vocabulary)
    print(source, "base", len(history), len(rows), flush=True)
    bank = motifs.cached(folder, history, rows, signals, draft)
    print(source, "joint cues", flush=True)
    bank.update(moments.cached(folder, history, rows, bank["id"]))
    info = {"inputs": digest(plan(rows)), "train": len(history), "invalid": int(bank["invalid"].sum()),
            "hashes": {k: array_hash(v) for k, v in bank.items()}}
    freeze(folder / "inputs.json", info)
    print(source, digest(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    a = p.parse_args()
    groups = exercise()
    for source in a.sources:
        prepare(*groups, source)
