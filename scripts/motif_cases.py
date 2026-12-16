"""A grouped PTM comparison and six reapplications to the existing benchmarks."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from credit_case_skills import controls
from hba_cases import BASE, cases, freeze, partition
from learn_scoped import EXP, STUDIES, cohort

from tcm_evo.caseskills import motifs, readings
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

DOCS = Path("docs/case_skills/motifs")
ROOT = EXP / "motifs"
ALL = ["grouped", *STUDIES]
SALT = "ffe7f65"


def split_by_text(rows):
    test = [int(digest([SALT, text_key(r.text)])[:12], 16) % 5 == 0 for r in rows]
    return {part: [replace(r, split=part) for r, held in zip(rows, test, strict=True) if held == (part == "test")]
            for part in ("train", "test")}


def prepare():
    """Offline data preparation. Assign the split using inputs alone before opening the source labels."""
    info = read_json(BASE / "dataset.json")
    if info != read_json(DOCS.parent / "hba/lock.json")["dataset"]:
        raise ValueError("wrong source dataset")
    raw = sorted([c for s in ("train", "valid", "test") for c in cases(BASE, 42, s)],
                 key=lambda c: int(c.cid.split("_")[1]))
    if len({r.cid for r in raw}) != 33765 or any(r.target for r in raw):
        raise ValueError("incomplete blind corpus")
    path = ROOT / "grouped"
    parts = split_by_text(raw)
    freeze(path / "partition.json", {k: plan(v) for k, v in parts.items()})
    by_id = {c.cid: c.target for s in ("train", "valid", "test") for c in cases(BASE, 42, s, blind=False)}
    dataset = {"salt": SALT, "source": digest(info), "vocab": info["vocab"], "folds": {}}
    for part, rows in parts.items():
        input_data = [[c.cid, list(c.cues), c.text] for c in rows]
        outcomes = [by_id[c.cid] for c in rows]
        freeze(path / (part+"_inputs.json"), input_data)
        freeze(path / (part+"_targets.json"), outcomes)
        dataset["folds"][part] = {"n": len(rows), "groups": len({text_key(c.text) for c in rows}),
                                  "inputs": digest(input_data), "targets": digest(outcomes)}
    freeze(path / "data.json", dataset)
    print(dataset, flush=True)


def grouped(part, *, blind=True):
    path = ROOT / "grouped"
    signature = read_json(path / "data.json")
    info = signature["folds"][part]
    inputs = read_json(path / (part+"_inputs.json"))
    vocab = tuple(read_json(BASE / "vocab.json"))
    if digest(inputs) != info["inputs"] or digest(vocab) != signature["vocab"]:
        raise ValueError("changed input")
    targets = [""]*len(inputs)
    if not blind:
        targets = read_json(path / (part+"_targets.json"))
        if digest(targets) != info["targets"]:
            raise ValueError("changed targets")
    return [Record(cid, part, tuple(cues), y, vocab, text) for (cid, cues, text), y in zip(inputs, targets, strict=True)]


def source(study, which):
    if study != "grouped":
        return cohort(EXP, study, which)
    dest = ROOT / study
    cold = read_json(BASE / "42/prior.json")["constant_ranking_for_all"]
    past, _ = partition(grouped("train"))
    freeze(dest / "cold.json", {"plan": plan(past), "constant_ranking_for_all": cold})
    train = grouped("train", blind=False)
    if which == "practice":
        past, rows = partition(train)
    else:
        past, rows = train, grouped(which)
    return past, rows, None, dest / which / "evidence"


def build(study, which):
    past, rows, draft, folder = source(study, which)
    if which != "practice" and any(c.target for c in rows):
        raise ValueError("expected blind cases")
    signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    bank = motifs.cached(ROOT / study / which, past, rows, signals, draft)
    return rows, bank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("prepare", "controls", "practice", "test"))
    p.add_argument("--studies", nargs="+", choices=ALL, default=ALL)
    a = p.parse_args()
    if a.job == "prepare":
        prepare()
    elif a.job == "controls":
        past, rows, _, _ = source("grouped", "test")
        controls(past, rows, ROOT / "grouped/test/controls")
    else:
        for study in a.studies:
            rows, bank = build(study, a.job)
            print(study, a.job, len(rows), bank["id"].shape, flush=True)


if __name__ == "__main__":
    main()
