"""Repeat text controls with the same auxiliary history as the agent. No test targets."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import sdpr_controls
from bridge_inputs import ROOT, isolate, training
from composition_cases import source
from credit_case_skills import controls
from hba_cases import freeze
from moment_cases import STUDIES

from tcm_evo.caseskills import neighbors
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.io import digest, read_json


def prepare(study, extra):
    history, rows, _, _ = source(study, "test")
    if any(c.target for c in rows):
        raise ValueError("unexpected test labels")
    isolate(extra, [*history, *rows])
    pool = history+extra
    verify_split(pool, rows)
    if not set(extra[0].vocabulary).issubset(history[0].vocabulary):
        raise ValueError("incompatible auxiliary vocabulary")
    folder = ROOT / study / "controls"
    print(study, len(pool), len(rows), flush=True)
    inputs = {"history": digest([(c.cid, c.key, c.herbs) for c in pool]),
              "plan": digest(plan(rows)), "vocabulary": digest(history[0].vocabulary),
              "code": [digest(Path(m.__file__).read_text(encoding="utf8")) for m in (sdpr_controls, neighbors)]}
    freeze(folder / "inputs.json", inputs)
    path = folder / "rankings.json"
    if not path.exists():
        controls(pool, rows, folder)
    result = {k: digest(read_json(folder / k / "predictions.json")) for k in ("text_knn10", "text_knn50", "LR")}
    freeze(path, {"inputs": digest(inputs), "outputs": result})
    print("verified", study, digest(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choices = [s for s in STUDIES if s != "sdpr"]
    p.add_argument("--studies", choices=choices, nargs="+", default=sorted(choices, key=lambda s: not s.isdigit()))
    args = p.parse_args()
    extra = training()
    for study in args.studies:
        prepare(study, extra)
