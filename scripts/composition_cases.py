"""Text-disjoint transfer inside PTM. Keep all labels in the existing sealed HBA files."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
import motif_cases as old
from credit_case_skills import controls
from hba_cases import BASE, cases, freeze
from learn_scoped import EXP

from tcm_evo.caseskills import motifs, readings
from tcm_evo.caseskills.evolve import stream_order, windows
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

DOCS = Path("docs/case_skills/compositions")
ROOT = EXP / "compositions"
PRIMARY = "fresh"
ALL = [PRIMARY, *old.ALL]
SALT = "0692f1e"


def assign(rows):
    held = [int(digest([SALT, text_key(c.text)])[:12], 16) % 5 == 0 for c in rows]
    return {split: [replace(c, split=split) for c, h in zip(rows, held, strict=True) if h == (split == "test")]
            for split in ("train", "test")}


def prepare():
    info = read_json(BASE / "dataset.json")
    if info != read_json(DOCS.parent / "hba/lock.json")["dataset"]:
        raise ValueError("source mismatch")
    raw = sorted([c for s in ("train", "valid", "test") for c in cases(BASE, 42, s)],
                 key=lambda c: int(c.cid.split("_")[1]))
    if len({c.cid for c in raw}) != 33765 or any(c.target for c in raw):
        raise ValueError("incomplete blind corpus")
    root = ROOT / PRIMARY
    parts = assign(raw)
    verify_split(parts["train"], parts["test"])
    freeze(root / "partition.json", {s: plan(v) for s, v in parts.items()})
    practice, prefix = windows(stream_order(parts["train"], 731), 8192, len(parts["train"]))
    cold = read_json(BASE / "42/prior.json")["constant_ranking_for_all"]
    freeze(root / "cold.json", {"plan": plan(prefix), "constant_ranking_for_all": cold})
    labels = {c.cid: c.target for s in ("train", "valid", "test") for c in cases(BASE, 42, s, blind=False)}
    facts = {"salt": SALT, "source": digest(info), "vocab": info["vocab"], "practice": len(practice),
             "prefix": len(prefix), "folds": {}}
    for split, group in parts.items():
        inputs = [[c.cid, list(c.cues), c.text] for c in group]
        targets = [labels[c.cid] for c in group]
        freeze(root / (split+"_inputs.json"), inputs)
        freeze(root / (split+"_targets.json"), targets)
        facts["folds"][split] = {"inputs": digest(inputs), "targets": digest(targets), "n": len(inputs),
                                 "groups": len({text_key(c.text) for c in group})}
    freeze(root / "data.json", facts)
    print(facts, flush=True)


def fresh(split, *, blind=True):
    from tcm_evo.caseskills.benchmark import Record

    root = ROOT / PRIMARY
    facts = read_json(root / "data.json")
    info = facts["folds"][split]
    inputs = read_json(root / (split+"_inputs.json"))
    vocab = tuple(read_json(BASE / "vocab.json"))
    if digest(inputs) != info["inputs"] or digest(vocab) != facts["vocab"]:
        raise ValueError("input mismatch")
    targets = [""]*len(inputs)
    if not blind:
        targets = read_json(root / (split+"_targets.json"))
        if digest(targets) != info["targets"]:
            raise ValueError("target mismatch")
    return [Record(cid, split, tuple(cues), y, vocab, text)
            for (cid, cues, text), y in zip(inputs, targets, strict=True)]


def source(study, part):
    if study != PRIMARY:
        return old.source(study, part)
    train = fresh("train", blind=False)
    if part == "practice":
        rows, past = windows(stream_order(train, 731), 8192, len(train))
        if plan(past) != read_json(ROOT / PRIMARY / "cold.json")["plan"]:
            raise ValueError("changed prefix")
    else:
        past, rows = train, fresh("test")
    verify_split(past, rows)
    return past, rows, None, ROOT / PRIMARY / part / "evidence"


def build(study, part):
    if study != PRIMARY:
        return old.build(study, part)
    past, rows, draft, folder = source(study, part)
    if part != "practice" and any(c.target for c in rows):
        raise ValueError("expected blind test")
    signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    return rows, motifs.cached(ROOT / PRIMARY / part, past, rows, signals, draft)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", choices=("prepare", "practice", "test", "controls"))
    for job in p.parse_args().jobs:
        if job == "prepare":
            prepare()
        elif job == "controls":
            past, rows, _, _ = source(PRIMARY, "test")
            controls(past, rows, ROOT / PRIMARY / "test/controls")
        else:
            rows, bank = build(PRIMARY, job)
            print(job, len(rows), bank["id"].shape, flush=True)


if __name__ == "__main__":
    main()
