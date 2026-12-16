"""Prepare independent text readings from previously revealed keyword-free PTM training cases."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from hba_cases import BASE, freeze
from learn_scoped import EXP

from tcm_evo.caseskills import readings
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, Record, mapping
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

DOCS = Path("docs/case_skills/bridge")
ROOT = EXP / "bridge"
BOOK = ROOT / "outside"


def training():
    path = EXP / "unmapped"
    vocab = mapping(DEFAULT_DATA / "herb_mapping.txt")
    empty = unmapped(path, vocab, "train", blind=True)
    warm, log = (read_json(path / name) for name in ("raw_plan.json", "raw_state.json"))
    if (digest(warm) != log["rollout"] or warm["plan"] != plan(empty) or len(warm["predictions"]) != len(empty)
            or digest(vocab) != warm["vocabulary"]
            or read_json(path / "audit.json") != read_json(DOCS.parent / "readings/lock_unmapped.json")["unmapped"]):
        raise ValueError("unverified auxiliary commitment")
    rows = unmapped(path, vocab, "train")
    verify_split(rows, [])
    if digest([(c.cid, c.herbs) for c in rows]) != log["reveal"]:
        raise ValueError("changed auxiliary labels")
    return rows


def texts():
    rows = read_json(BASE / "inputs.json")
    if digest(rows) != read_json(DOCS.parent / "hba/lock.json")["dataset"]["inputs"]:
        raise ValueError("different PTM input vocabulary")
    return sorted({r[-1] for r in rows})


def isolate(history, rows):
    verify_split(history, rows)
    if {text_key(c.text) for c in history}.intersection(text_key(c.text) for c in rows):
        raise ValueError("overlapping source and destination text")


def prepare():
    history = training()
    vocab = history[0].vocabulary
    unique = texts()
    queries = [Record("text_"+str(i), "blind", (), "", vocab, t) for i, t in enumerate(unique)]
    isolate(history, queries)
    manifest = {"training": digest([(r.cid, r.key, r.herbs) for r in history]), "vocab": digest(vocab),
                "n": len(history), "queries": digest(unique), "unique": len(unique), "views": {}}
    for mode in readings.MODES:
        print("project", mode, len(history), len(queries), flush=True)
        readings.prepare(ROOT, BOOK.name, history, queries, mode)
        manifest["views"][mode] = read_json(BOOK / (mode+".json"))
    freeze(ROOT / "auxiliary.json", manifest)
    print("verified", digest(manifest), flush=True)


def attach(rows, ids):
    """Read-only lookup by exact query text and candidate name. Never use a query's target."""
    manifest = read_json(ROOT / "auxiliary.json")
    unique = texts()
    vocab = mapping(DEFAULT_DATA / "herb_mapping.txt")
    if digest(vocab) != manifest["vocab"] or digest(unique) != manifest["queries"]:
        raise ValueError("changed auxiliary evidence")
    lookup = {t: i for i, t in enumerate(unique)}
    column = {h: i for i, h in enumerate(vocab)}
    if (not rows or len(ids) != len(rows) or any(c.vocabulary != rows[0].vocabulary for c in rows)
            or ids.min() < 0 or ids.max() >= len(rows[0].vocabulary)):
        raise ValueError("unaligned candidates")
    query = np.asarray([lookup[c.text] for c in rows])
    labels = np.array([column.get(h, -1) for h in rows[0].vocabulary])[ids]
    out = {}
    for mode in readings.MODES:
        file = BOOK / (mode+".npz")
        if readings._sha(file) != manifest["views"][mode]["sha256"]:
            raise ValueError("auxiliary checksum mismatch")
        with np.load(file, allow_pickle=False) as source:
            # Labels with no source column receive absolutely no auxiliary vote.
            delta = source["change"][query[:, None], labels]
            out[mode] = np.where(labels >= 0, delta, 0.)
            out[mode+"_width"] = source["width"][query]
            if mode == "span":
                out["background"] = np.where(labels >= 0, source["prior"][labels], 0.)
    return out


if __name__ == "__main__":
    prepare()
