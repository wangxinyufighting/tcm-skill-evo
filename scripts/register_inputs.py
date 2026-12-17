"""Restore the prediction actually in effect on each practice case, never a later hindsight version."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import training
from compare_case_skills import match
from coverage_inputs import DIRECTORY, REPORTS
from fragment_inputs import DOCS as OLD
from fragment_inputs import ROOT as TEXT
from fragment_inputs import STUDIES, cases, freeze, hashes
from project_fragment_vocab import BASE, BOOK, project

from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

ROOT = TEXT.parent / "register"
DOCS = OLD.parent / "register"


def histories():
    original = training()
    targets = read_json(BOOK / "targets.json")
    audit = read_json(OLD / "vocabulary.json")
    vocab = tuple(read_json(BASE / "vocab.json"))
    priors = read_json(BOOK / "prior.json")
    if (digest(targets) != audit["targets"] or digest(priors) != audit["prior"] or digest(vocab) != priors["vocab"]
            or priors["plan"] != plan(original)):
        raise ValueError("unverified auxiliary records")
    full = project(original, targets, vocab)
    shared = set(original[0].vocabulary)
    if any(set(c.herbs).intersection(shared) != set(old.herbs) for c, old in zip(full, original, strict=True)):
        raise ValueError("different auxiliary labels")
    return {len(vocab): full, len(shared): original}


def sources(study):
    return (TEXT, OLD) if study == "sdpr" else (DIRECTORY, REPORTS)


def recover(study, part, rows):
    directory, docs = sources(study)
    root = directory / study
    if part == "test":
        if any(c.target or c.split != "test" for c in rows):
            raise ValueError("only blind evaluation rows allowed")
        base = match(root / "test/agent/predictions.json", rows)
        expected = read_json(docs / "submitted.json")["studies"][study]["rankings"]["agent"]
        if digest(base) != expected:
            raise ValueError("changed parent test rank")
        idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
        return np.array([[idx[h] for h in base[r.key]] or [-1]*20 for r in rows], np.int16), expected
    if part != "practice" or any(c.split != "train" for c in rows):
        raise ValueError("unexpected split")
    state = read_json(root / "shown/state.json")
    signature = read_json(docs / "lock.json")["studies"][study]["shown"]["state"]
    if digest(state) != signature:
        raise ValueError("changed parent decisions")
    base = np.empty((len(rows), 20), dtype=np.int16)
    for i, (pos, h) in enumerate(zip(schedule(rows, 8), state["history"], strict=True)):
        trial = read_json(root / "shown" / f"rollouts/{i:02d}.json")
        if (digest(trial) != h["submission"] or trial["plan"] != plan([rows[j] for j in pos])
                or h["active"] != trial["active"]):
            raise ValueError("different baseline policy")
        base[pos] = trial["rankings"][h["active"]]
    return base, signature


def prefix(study, part):
    if study not in STUDIES or part not in ("practice", "test"):
        raise ValueError("unknown cohort")
    past, rows, _, _ = cases(study, part)
    verify_split(past, rows)
    if part == "test" and any(r.target for r in rows):
        raise ValueError("unsealed cases")
    if part == "practice" and any(r.split != "train" for r in rows):
        raise ValueError("only training data allowed")
    seen = {text_key(c.text) for c in past}
    repeated = np.array([text_key(c.text) in seen for c in rows])
    if part == "practice" and repeated.any():
        raise ValueError("overlapping exercise")
    base, signature = recover(study, part, rows)
    cfg = {"training": digest([(c.cid, c.key, c.herbs) for c in past]),
           "queries": digest(plan(rows)), "vocab": digest(rows[0].vocabulary), "parent": signature,
           "source": digest(Path(__file__).read_text(encoding="utf8"))}
    ref = read_json(TEXT / study / part / "evidence.json")["config"]
    if cfg["training"] != ref["training"] or cfg["queries"] != ref["rows"]:
        raise ValueError("different training history")
    with directory_lock(ROOT / study / part):
        freeze(ROOT / study / part / "start.json", {**cfg, "arrays": hashes({"base": base, "repeat": repeated})})
    return past, rows, base, repeated


def inputs(study, part, aux):
    past, rows, anchor, repeated = prefix(study, part)
    rest = aux[len(rows[0].vocabulary)]
    verify_split([*past, *rest], rows)
    if {text_key(r.text) for r in rest}.intersection(text_key(r.text) for r in [*past, *rows]):
        raise ValueError("overlapping auxiliary training")
    return past, rest, rows, anchor, repeated
