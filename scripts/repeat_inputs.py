"""Apply the old agent's frozen program with and without identical-text kernel support."""
from __future__ import annotations

import json
from collections import defaultdict

import _bootstrap  # noqa: F401
import numpy as np
from hba_cases import freeze
from moment_cases import REPORT
from repeat_cases import ACTIVE, ROOT, batch, fingerprint, practice, source

from tcm_evo.caseskills import moment_rules, moments, slot_edits
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.caseskills.transfer import encoded, plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import atomic_text, digest, read_json


def scores(bank, card):
    value = moment_rules.start(bank)
    for k, mask in moment_rules.bands(bank).items():
        a, b, mix, smooth, gain, prior = card[k]
        if not gain or not mask.any():
            continue
        left = bank[a][mask]/(bank[a+"_mass"][mask]+smooth)
        right = bank[b][mask]/(bank[b+"_mass"][mask]+smooth)
        value[mask] += gain*(mix*left+(1-mix)*right+prior*bank["prior"][mask])
    expected = moment_rules.rank(bank, card)
    actual = slot_edits.sort_ids(bank, value)
    actual[bank["invalid"]] = -1
    if not np.array_equal(expected, actual):
        raise ValueError("old policy mismatch")
    return value


def remove_equal(past, rows, bank, card):
    """Keep the lexical start, IDF and priors. Mask matching texts in the joint component only."""
    verify_split(past, rows)
    names = {h: i for i, h in enumerate(past[0].vocabulary)}
    labels = encoded(past, names)
    p = labels.mean(0)
    indexes = defaultdict(list)
    for j, c in enumerate(past):
        indexes[text_key(c.text)].append(j)
    needed = {"long3", *(v for k in moment_rules.BANDS for v in card[k][:2])}
    views = {v for v in moments.VIEWS if any(t.startswith(v) for t in needed)}
    if "cross" in needed:
        views.update(("near", "long"))
    readers = {v: moments.factors(past, rows, v) for v in sorted(views)}
    clean = dict(bank)
    for k in sorted(needed):
        clean[k] = bank[k].copy()
        clean[k+"_mass"] = bank[k+"_mass"].copy()
    for j, row in enumerate(rows):
        same = indexes.get(text_key(row.text), [])
        if not same:
            continue
        weights = {v: (x[same] @ z[j].T).toarray().ravel() for v, (x, z) in readers.items()}
        ids = bank["id"][j]
        y = labels[np.ix_(same, ids)]
        for k in sorted(needed):
            if k == "cross":
                a, b = weights["near"], weights["long"]
                w = a*b*((a+b)*.5)
            else:
                w = weights[k[:-1]]**int(k[-1])
            amount = float(w.sum())
            mass = float(bank[k+"_mass"][j, 0])-amount
            if mass < -1e-4*max(1., amount):
                raise ValueError("masked more mass than available")
            clean[k+"_mass"][j, 0] = max(0., mass)
            clean[k][j] -= w @ y-amount*p[ids]
            if mass <= 1e-6:
                clean[k][j] = 0.
    return clean


def inputs(study, part):
    rows, bank = batch(study, part)
    folder = ROOT / study / part
    if fingerprint(rows, bank) != read_json(folder / "fingerprint.json"):
        raise ValueError("different replay bank")
    if part == "practice":
        past = practice(study)[0]
        bank.update(moments.cached(folder, past, rows, bank["id"]))
    else:
        past = source(study, "test")[0]
    step = read_json(REPORT / "lock.json")["studies"][study]["shown"]
    card = step["programs"][step["decisions"][-1]["selected"]]
    selected = np.flatnonzero(bank["count"].ravel() > 0)
    if not len(selected):
        raise ValueError("no repeated indications")
    subset = [rows[i] for i in selected]
    reduced = partial(bank, selected)
    clean = remove_equal(past, subset, reduced, card)
    start = moment_rules.start(reduced)
    data = {k: reduced[k] for k in ("id", "invalid", "prior", "distinct", "votes", "unique", "count")}
    data.update(start=start, current=scores(reduced, card), masked=scores(clean, card))
    return subset, data, selected


def record(study, part):
    rows, data, selected = inputs(study, part)
    folder = ROOT / study / part
    # Store the compact case-aligned statistics, excluding all exercise and test labels.
    payload = {"rows": plan(rows), "index": selected.tolist(), "values": {k: v.tolist() for k, v in data.items()},
               "types": {k: str(v.dtype) for k, v in data.items()}}
    meta = {"sha": digest(payload), "arrays": {k: array_hash(v) for k, v in data.items()}}
    path = folder / "compact.json"
    if path.exists() and read_json(path) != payload:
        raise ValueError("conflicting cached statistics")
    atomic_text(path, json.dumps(payload, separators=(",", ":")))
    freeze(folder / "record.json", meta)
    print("prepared", study, part, len(rows), flush=True)


def restore(study, part):
    folder = ROOT / study / part
    payload = read_json(folder / "compact.json")
    meta = read_json(folder / "record.json")
    if digest(payload) != meta["sha"]:
        raise ValueError("changed observations")
    data = {k: np.array(v, dtype=payload["types"][k]) for k, v in payload["values"].items()}
    if {k: array_hash(v) for k, v in data.items()} != meta["arrays"]:
        raise ValueError("changed values")
    if part == "practice":
        index = {c.cid: c for c in source(study, "practice")[0]}
        rows = [index[c["cid"]] for c in payload["rows"]]
    else:
        test = source(study, "test")[1]
        rows = [test[j] for j in payload["index"]]
        if any(c.target for c in rows):
            raise ValueError("unsealed queries")
    if plan(rows) != payload["rows"]:
        raise ValueError("changed cases")
    return rows, data


if __name__ == "__main__":
    for split in ("practice", "test"):
        for name in ACTIVE:
            record(name, split)
