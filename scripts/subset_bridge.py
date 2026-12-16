"""Repeat the historical clean-text and single-reference diagnostics without changing predictions."""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_bridge import DOCS, EXP, collect, source
from eval_bridge import DEFAULT_DATA, KEYS, labels, paired, plan, row_scores, text_key
from hba_cases import freeze

from tcm_evo.io import digest, read_json


def subsets(past, blind):
    audit = read_json(EXP / "inputs/audit.json")
    for split in ("train", "test"):
        path = DEFAULT_DATA / f"{split}_id.txt"
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != audit["sha256"][path.name]:
            raise ValueError("changed SDPR source")
    known = {text_key(c.text) for c in past}
    same = {c.cid for c in blind if text_key(c.text) in known}
    if same != set(audit["test"]["seen_text"]):
        raise ValueError("changed recurring cases")
    ambiguous = set(audit["test"]["ambiguous"])
    names = re.compile("|".join(re.escape(h) for h in past[0].vocabulary if len(h) >= 2))
    counts = Counter(c.group for c in blind)
    masks = {"clean_novel": [c.cid not in same | ambiguous and not names.search(c.text) for c in blind],
             "one_ref": [counts[c.group] == 1 for c in blind],
             "many_refs": [counts[c.group] >= 10 for c in blind]}
    if len(ambiguous) != 10 or sum(masks["clean_novel"]) != 2945:
        raise ValueError("changed historical filters")
    return {k: np.asarray(v, bool) for k, v in masks.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("seal", "score"))
    args = p.parse_args()
    past, blind, _, _ = source("sdpr", "test")
    lock = read_json(DOCS / "lock.json")
    ranks, verified, _ = collect("sdpr", past, blind, lock)
    first = read_json(DOCS / "forecasts.json")
    if (first["lock"] != digest(lock) or any(verified["rankings"][k] != v for k, v in first["rankings"]["sdpr"].items())
            or any(c.target for c in blind)):
        raise ValueError("changed SDPR forecasts")
    groups = subsets(past, blind)
    spec = {"script": digest(Path(__file__).read_text(encoding="utf8")), "submission": digest(verified),
            "sets": {k: {"members": digest([c.cid for c, m in zip(blind, mask, strict=True) if m]),
                         "n": int(mask.sum())} for k, mask in groups.items()}}
    if args.command == "seal":
        freeze(DOCS / "subsets.json", spec)
        print(spec["sets"])
        return
    signed = read_json(DOCS / "submitted.json")
    report = read_json(DOCS / "scores.json")
    if (verified != signed["studies"]["sdpr"] or spec != read_json(DOCS / "subsets.json")
            or digest(signed) != report["submitted"]):
        raise ValueError("changed study")
    rows = labels("sdpr")
    if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != report["sdpr"]["targets"]:
        raise ValueError("changed targets")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    full = {k: row_scores(rows, v, head)[:, [0, 2, -1]] for k, v in ranks.items()}
    for arm, matrix in full.items():
        if not np.allclose(matrix.mean(0), [report["sdpr"]["scores"][arm][m] for m in KEYS], atol=1e-10, rtol=0):
            raise ValueError("different full scores")
    out = {"spec": digest(spec), "submitted": digest(signed), "sets": {}}
    for key, mask in groups.items():
        ids = [c.group for c, m in zip(rows, mask, strict=True) if m]
        scores = {k: v[mask] for k, v in full.items()}
        out["sets"][key] = {"n": len(ids), "groups": len(set(ids)),
                             "means": {k: dict(zip(KEYS, m.mean(0).tolist(), strict=True)) for k, m in scores.items()},
                             "deltas": paired(ids, scores, "agent", KEYS, lock["bootstrap"])}
        print(key, len(ids), len(set(ids)), flush=True)
    freeze(DOCS / "subset_scores.json", out)


if __name__ == "__main__":
    main()
