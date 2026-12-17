"""Reconstruct ordinal versus continuous confidence at both versions of the reader."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import renewal_margin
from renewal_inputs import (
    ROOT,
    STUDIES,
    freeze,
    hashes,
    practice,
    store_arrays,
    test_inputs,
)
from renewal_margin import recover

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json


def restore(name, part):
    if part == "practice":
        rows, bank, proof = practice(name)
        prior = digest(proof)
    elif part == "test":
        _, rows, base, repeat = test_inputs(name)
        bank = {"new": base, "repeat": repeat}
        prior = digest(hashes(bank))
    else:
        raise ValueError("invalid role")
    folder = ROOT / name / part
    meta = {"prior": prior, "queries": digest(plan(rows)),
            "source": {p.name: digest(p.read_text(encoding="utf8")) for p in
                       (Path(__file__), Path(renewal_margin.__file__))}}
    file = folder / "anchor.npz"
    doc = folder / "anchor.json"
    with directory_lock(folder):
        if not doc.exists():
            margin = recover(name, rows, part)
            bank["confidence"] = margin
            store_arrays(file, bank)
            freeze(doc, {"inputs": meta, "hashes": hashes(bank)})
        else:
            with np.load(file, allow_pickle=False) as stored:
                bank = dict(stored)
            if read_json(doc) != {"inputs": meta, "hashes": hashes(bank)}:
                raise ValueError("different upstream predictions")
    return rows, bank, digest(read_json(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("practice", "test"))
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = p.parse_args()
    for s in args.studies:
        group, data, signature = restore(s, args.part)
        print(s, len(group), int((data["new"][:, 0] < 0).sum()), signature, flush=True)
