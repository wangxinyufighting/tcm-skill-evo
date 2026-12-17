"""Rebuild the missing columns in the frozen agent's auxiliary readings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import BOOK as TEXT
from bridge_inputs import isolate, texts, training
from fragment_inputs import DOCS, ROOT, freeze, hashes, store_arrays
from recover_fragment_vocab import BASE, BOOK
from reopen_auxiliary import BOOK as MOMENT
from reopen_auxiliary import MODES, joint

from tcm_evo.caseskills import readings
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.transfer import verify_split
from tcm_evo.io import digest, directory_lock, read_json

DIRECTORY = ROOT / "completion"
REPORTS = DOCS / "coverage"


@dataclass(frozen=True)
class ColumnRecord:
    cid: str
    split: str
    vocabulary: tuple[str, ...]
    text: str
    herbs: tuple[str, ...]


def project(history, labels, words):
    verify_split(history, [])
    if len(history) != len(labels) or len(set(words)) != len(words):
        raise ValueError("unexpected columns")
    output = []
    for c, (cid, target) in zip(history, labels, strict=True):
        if cid != c.cid:
            raise ValueError("incorrect label assignment")
        active = {int(j) for j in target.split()}
        if not active or min(active) < 0 or max(active) >= len(words):
            raise ValueError("unknown label")
        output.append(ColumnRecord(cid, c.split, words, c.text, tuple(words[i] for i in sorted(active))))
    return output


def main():
    audit = read_json(DOCS / "vocabulary.json")
    labels = read_json(BOOK / "targets.json")
    vocab = tuple(read_json(BASE / "vocab.json"))
    if (digest(labels) != audit["targets"] or digest(read_json(BOOK / "prior.json")) != audit["prior"]
            or digest(vocab) != read_json(BOOK / "prior.json")["vocab"]):
        raise ValueError("missing recovery")
    history = training()
    shared = history[0].vocabulary
    # Include the first original label as a positive control. Columns are computed independently.
    missing = tuple(h for h in vocab if h not in shared)
    columns = (shared[0], *missing)
    full = project(history, labels, vocab)
    if any(set(c.herbs).intersection(shared) != set(r.herbs) for c, r in zip(full, history, strict=True)):
        raise ValueError("changed shared labels")
    kept = set(columns)
    past = [ColumnRecord(c.cid, "train", columns, c.text, tuple(h for h in c.herbs if h in kept)) for c in full]
    del full
    universe = texts()
    rows = [Record("ptm_text_"+str(j), "blind", (), "", columns, t) for j, t in enumerate(universe)]
    isolate(past, rows)
    config = {"recovery": digest(audit), "queries": digest(universe), "n": len(rows), "columns": list(columns),
              "script": digest(Path(__file__).read_text(encoding="utf8"))}
    controls = {}
    with directory_lock(DIRECTORY):
        freeze(DIRECTORY / "inputs.json", config)
        for mode in (*readings.MODES, *MODES):
            original = mode in readings.MODES
            folder = TEXT if original else MOMENT
            path = DIRECTORY / (mode+".npz")
            if not path.exists():
                result = readings.read(past, rows, mode) if original else joint(past, rows, mode)
                store_arrays(path, result)
                del result
            with np.load(path, allow_pickle=False) as data:
                current = dict(data)
            errors = {}
            with np.load(folder / path.name, allow_pickle=False) as before:
                for key, values in current.items():
                    if key == "width":
                        error = float(np.max(np.abs(values-before[key])))
                    else:
                        error = float(np.max(np.abs(values[..., 0]-before[key][..., 0])))
                    if not error < 2e-6:
                        raise ValueError(f"different shared control in {mode} {key}: {error}")
                    errors[key] = error
            controls[mode] = {"errors": errors, "values": hashes(current)}
            freeze(DIRECTORY / (mode+".json"), controls[mode])
            print(mode, errors, flush=True)
    freeze(REPORTS / "matrix.json", {"config": config, "views": controls})


if __name__ == "__main__":
    main()
