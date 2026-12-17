"""Build growing evidence and submit fixed prospective controls before the agent's replay."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from outpatient_cases import DOCS, ROOT, bank, hashes, m, o, panel, store_arrays

from tcm_evo.caseskills import outpatient_errors as ledger
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, directory_lock, read_json


def views(prefix, y, late, errors, rows, tag):
    base, evidence = bank(prefix, y, rows, tag)
    if late and late != prefix[-len(late):]:
        raise ValueError("feedback must be a revealed training suffix")
    folder = ROOT / "memory" / tag
    meta = {"base": evidence, "past": o.plan(late), "errors": array_hash(errors),
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(ledger.__file__))}}
    with directory_lock(folder):
        record, path = folder / "ledger.json", folder / "ledger.npz"
        if not record.exists():
            table = ledger.correction(late, errors, rows, y.shape[1])
            store_arrays(path, table)
            o.freeze(record, {**meta, "signals": hashes(table)})
        with np.load(path, allow_pickle=False) as f:
            table = dict(f)
        if read_json(record) != {**meta, "signals": hashes(table)}:
            raise ValueError("different feedback")
    return {**base, **table}, digest(read_json(record))


def fixed(table):
    result = {k: m.top(table[k]) for k in m.READERS}
    for error in ledger.ERRORS:
        result[error] = m.top(table["context"]+table[error])
    return result


def history(*, build=False):
    prefix, windows, y, cold = o.warm_up()
    late, errors = [], np.zeros((0, y.shape[1]), np.float32)
    report = {"pilot": digest(read_json(DOCS / "pilot.json")), "cold": cold, "windows": []}
    for i, rows in enumerate(windows):
        directory = ROOT / "controls" / str(i)
        table, stamp = views(prefix, y, late, errors, rows, str(i))
        if build:
            rankings = fixed(table)
            receipt = o.submit(directory, rows, rankings, {"evidence": stamp})
        else:
            receipt = read_json(DOCS / "evidence.json")["windows"][i]["receipt"]
        observed, ranks = o.reveal(directory, rows, receipt)
        if read_json(directory / "receipt.json")["policy"] != digest({"evidence": stamp}):
            raise ValueError("changed exercise")
        hits = panel(ranks, observed)
        if i < 2:
            previous = read_json(DOCS / "pilot.json")["windows"][i]
            if (previous["hits"] != {k: hits[k] for k in m.READERS} or previous["feedback"] != array_hash(observed)):
                raise ValueError("pilot mismatch")
        report["windows"].append({"n": len(rows), "receipt": receipt, "hits": hits,
                                  "signals": stamp, "feedback": array_hash(observed)})
        errors = np.vstack((errors, observed.astype(np.float32)-table["context"]))
        y = np.vstack((y, observed))
        prefix.extend(rows)
        late.extend(rows)
        if build:
            print(i, len(rows), hits["context"], hits["error_context"], flush=True)
    report["final"] = {"rows": o.plan(prefix), "labels": array_hash(y), "correction": array_hash(errors)}
    o.freeze(DOCS / "evidence.json", report)
    return prefix, y, late, errors


def stored(rows, tag):
    folder = ROOT / "memory" / tag
    data = read_json(folder / "source.json")
    record = read_json(folder / "ledger.json")
    with np.load(folder / "reads.npz", allow_pickle=False) as f:
        base = dict(f)
    with np.load(folder / "ledger.npz", allow_pickle=False) as f:
        error = dict(f)
    if (record["base"] != digest(data) or data["queries"] != o.plan(rows)
            or hashes(base) != data["data"] or hashes(error) != record["signals"]):
        raise ValueError("changed exercise inputs")
    return {**base, **error}, digest(record)


if __name__ == "__main__":
    with directory_lock(ROOT / "controls"):
        history(build=True)
