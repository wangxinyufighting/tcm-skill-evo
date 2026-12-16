"""Prepare leave-prescription-out revision exercises from an already revealed training prefix."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from composition_cases import EXP, source
from hba_cases import freeze
from moment_cases import STUDIES, build

from tcm_evo.caseskills import motifs, readings
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ROOT = EXP / "repeat"
DOCS = Path("docs/case_skills/repeat")
ACTIVE = [s for s in STUDIES if s.isdigit() or s == "sdpr"]


def exercise(revealed):
    """Offline partition only. Never apply this function to evaluation records."""
    verify_split(revealed, [])
    pool = defaultdict(lambda: defaultdict(list))
    for c in revealed:
        pool[text_key(c.text)][frozenset(c.herbs)].append(c.cid)
    held = set()
    for refs in pool.values():
        if len(refs) < 2:
            continue
        # No label names, label lengths or choice of desired labels in the ordering.
        ordered = sorted(refs.values(), key=lambda ids: digest(["4dcb9be", sorted(ids)]))
        for group in ordered[:len(ordered)//2]:
            held.update(group)
    return [c for c in revealed if c.cid not in held], [c for c in revealed if c.cid in held]


def prepare(study):
    # source() verifies a pre-reveal cold plan or SDPR's original rollout signatures.
    revealed = source(study, "practice")[0]
    past, rows = exercise(revealed)
    folder = ROOT / study / "practice"
    freeze(folder / "split.json", {"inputs": digest(plan(revealed)), "past": plan(past), "query": plan(rows)})
    print("split", study, len(revealed), len(past), len(rows), flush=True)


def practice(study):
    folder = ROOT / study / "practice"
    split = read_json(folder / "split.json")
    revealed = source(study, "practice")[0]
    index = {r.cid: r for r in revealed}
    past, rows = ([index[item["cid"]] for item in split[k]] for k in ("past", "query"))
    if split != {"inputs": digest(plan(revealed)), "past": plan(past), "query": plan(rows)}:
        raise ValueError("changed input")
    verify_split(past, rows)
    if len(past)+len(rows) != len(revealed):
        raise ValueError("incomplete split")
    signals = readings.hydrate(readings.compile_books(folder / "evidence", past, [], rows), slice(None))
    bank = motifs.cached(folder, past, rows, signals, None)
    return past, rows, bank


def evidence(past, rows, bank):
    verify_split(past, rows)
    vocab = {h: i for i, h in enumerate(past[0].vocabulary)}
    pool = defaultdict(list)
    for c in past:
        pool[text_key(c.text)].append(c)
    ids = bank["id"]
    if len(rows) != len(ids):
        raise ValueError("unmatched candidates")
    n = np.zeros((len(rows), 1), np.float32)
    distinct = np.zeros_like(n)
    votes = np.zeros_like(ids, np.float32)
    unique = np.zeros_like(votes)
    for i, c in enumerate(rows):
        group = pool.get(text_key(c.text), [])
        if not group:
            continue
        repeats = [frozenset(vocab[h] for h in r.herbs) for r in group]
        sets = set(repeats)
        n[i] = len(repeats)
        distinct[i] = len(sets)
        for opinions, values in ((repeats, votes), (sets, unique)):
            totals = np.bincount([h for labels in opinions for h in labels], minlength=len(vocab))
            values[i] = totals[ids[i]]/len(opinions)
    return dict(bank, count=n, distinct=distinct, votes=votes, unique=unique)


def batch(study, part):
    if part == "practice":
        past, rows, bank = practice(study)
    else:
        past, rows, _, _ = source(study, "test")
        clean, bank = build(study, "test")
        if plan(rows) != plan(clean) or any(c.target for c in rows):
            raise ValueError("expected sealed evaluation inputs")
    env = evidence(past, rows, bank)
    if part == "practice" and not env["count"].all():
        raise ValueError("exercise without a known prescription")
    return rows, env


def fingerprint(rows, env):
    return {"rows": digest(plan(rows)), "n": len(rows), "exposed": int((env["count"] > 0).sum()),
            "arrays": {k: array_hash(v) for k, v in env.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", default=ACTIVE, choices=ACTIVE)
    a = p.parse_args()
    for k in a.studies:
        prepare(k)
    for part in ("practice", "test"):
        for k in a.studies:
            stats = fingerprint(*batch(k, part))
            freeze(ROOT / k / part / "fingerprint.json", stats)
            print(part, k, stats["n"], stats["exposed"], flush=True)
