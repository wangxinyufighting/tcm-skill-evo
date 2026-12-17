"""Align training-only differential phrase evidence to the deployed pre-correction rankings."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from pilot_conditional import DOCS, ROOT
from renewal_inputs import STUDIES, cases, freeze, hashes, store_arrays
from renewal_scale import restore

from tcm_evo.caseskills.conditional import contrast
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.io import digest, directory_lock, read_json


def source(study, part):
    rows, prior, stamp = restore(study, part)
    past, blind, _, _ = cases(study, part)
    verify_split(past, rows)
    if plan(blind) != plan(rows) or (part == "test" and any(c.target for c in rows)):
        raise ValueError("different cases")
    folder = ROOT / study / part
    proof = {"parent": stamp, "plan": digest(plan(rows)), "prefix": digest([(r.cid, r.key, r.herbs) for r in past]),
             "code": digest(Path(__file__).read_text(encoding="utf8")),
             "pilot": digest(read_json(DOCS / "pilot.json"))}
    file, record = folder / "evidence.npz", folder / "source.json"
    with directory_lock(folder):
        if not record.exists():
            signals = contrast(past, rows, prior["new"])
            if not np.array_equal(signals["repeat"], prior.get("repeat", np.zeros(len(rows), bool))):
                raise ValueError("different repeated rows")
            bank = {**signals, "new": prior["new"], "confidence": prior["confidence"]}
            store_arrays(file, bank)
            freeze(record, {**proof, "hashes": hashes(bank)})
        with np.load(file, allow_pickle=False) as saved:
            bank = dict(saved)
        if read_json(record) != {**proof, "hashes": hashes(bank)}:
            raise ValueError("changed evidence")
        if study == "42" and part == "practice":
            pilot = read_json(DOCS / "pilot.json")
            if hashes({k: bank[k] for k in pilot["evidence"]}) != pilot["evidence"] or pilot["source"] != stamp:
                raise ValueError("changed pilot")
    return rows, bank, digest(read_json(record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("practice", "test"))
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = p.parse_args()
    for s in args.studies:
        group, data, signature = source(s, args.part)
        print(s, len(group), int((data["n"] >= 2).sum()), signature, flush=True)
