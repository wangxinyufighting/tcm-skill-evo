"""Materialize joint readings without opening evaluation targets."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from composition_cases import ALL, EXP, PRIMARY, ROOT, old, source

from tcm_evo.caseskills import moments
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, read_json

STUDIES = [PRIMARY, "grouped", "sdpr", *[k for k in ALL if k.isdigit()]]
OUT = EXP / "moments"
REPORT = Path("docs/case_skills/moments")
PREVIOUS = REPORT.parent / "compositions"


def build(study, part):
    past, rows, _, _ = source(study, part)
    if part == "test" and any(c.target for c in rows):
        raise ValueError("expected sealed labels")
    path = (ROOT if study == PRIMARY else old.ROOT) / study / part
    info = read_json(path / "signals.json")
    locked = read_json(PREVIOUS / "lock.json")["studies"][study]["inputs"][part]
    if digest(info) != locked:
        raise ValueError("unexpected starting point")
    with np.load(path / "signals.npz", allow_pickle=False) as f:
        bank = dict(f)
    if {k: array_hash(v) for k, v in bank.items()} != info["hashes"]:
        raise ValueError("starting signals changed")
    folder = OUT / study / part
    bank.update(moments.cached(folder, past, rows, bank["id"]))
    return rows, bank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", nargs="+", choices=("practice", "test"), default=["practice", "test"])
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    a = p.parse_args()
    for part in a.parts:
        for study in a.studies:
            rows, bank = build(study, part)
            print(study, part, len(rows), len(bank), flush=True)
