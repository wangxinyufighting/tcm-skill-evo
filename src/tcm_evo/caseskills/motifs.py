"""Independent counts for structural and long-distance text cues from revealed PTM records."""
from __future__ import annotations

import os
import re
import tempfile
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ..io import digest, directory_lock, read_json, save_json
from .local_actions import environment
from .reading_stream import array_hash
from .transfer import encoded, plan, verify_split

VIEWS = ("edge", "shape", "link", "distant", "seam", "letter")
HAN = re.compile(r"[\u3400-\u9fff]+")
WIDTH = 48
VERSION = 1


def cues(text, mode):
    clauses = HAN.findall(text)
    s = "".join(clauses)
    if mode == "edge":
        return ({"^"+w[0] for w in clauses} | {w[-1]+"$" for w in clauses}
                | ({"@"+s[:2]} if s else set()))
    if mode == "shape":
        return ({":"+str(len(w)) for w in clauses} | {f"c{len(clauses)}", f"l{len(text)//8}"}
                | (set(text) & set("，.。！？、；：,;…（）()")))
    if mode == "seam":
        return {a[-1]+b[0] for i, a in enumerate(clauses) for b in clauses[i+1:i+4]} | {
            "^"+a[0]+b[0] for i, a in enumerate(clauses) for b in clauses[i+1:i+4]}
    if mode == "letter":
        return set(s)
    if mode in ("link", "distant"):
        lo, hi = (4, 14) if mode == "link" else (14, 27)
        return {c+d for i, c in enumerate(s) for d in s[i+lo:i+hi]}
    raise ValueError("unknown cue")


def incidence(rows, field, lookup):
    cols, pointers = array("i"), array("i", [0])
    for row in rows:
        cols.extend(lookup[k] for k in cues(row.text, field) if k in lookup)
        pointers.append(len(cols))
    result = csr_matrix((np.ones(len(cols), np.float32), cols, pointers), shape=(len(rows), len(lookup)))
    result.sort_indices()
    return result


def project(past, rows, targets, p, field, idx):
    """A trigger votes by its smoothed frequency shift. No case or label string in a skill."""
    verify_split(past, rows)
    prior_count = Counter(c for r in past for c in cues(r.text, field))
    lookup = {c: i for i, c in enumerate(sorted(c for c, n in prior_count.items() if n >= 2))}
    del prior_count
    x, z = [incidence(batch, field, lookup) for batch in (past, rows)]
    n = np.asarray(x.sum(0)).ravel()
    # Keep both the co-counts and the query-to-vocabulary product sparse until after projection.
    counts = x.T.tocsr() @ targets
    weights = z.multiply(1/(n+6)).tocsr()
    delta = (weights @ counts).toarray() - (weights @ n)[:, None]*p
    width = np.asarray(z.sum(1))
    return np.take_along_axis(delta/np.sqrt(2+width), idx, axis=1), width


def compile_bank(past, rows, signals, draft):
    verify_split(past, rows)
    env = environment(past, rows, signals, draft)
    p, x, one, two = (env[k] for k in ("p", "x", "one", "two"))
    base = p + 1.2*(x+.2*one+.2*two)*(.13/(p+.03))**.32
    if draft is not None:
        base += env["draft"]
    idx = np.argsort(-base, axis=1, kind="stable")[:, :WIDTH].astype(np.int32)

    def get(x):
        return np.take_along_axis(np.broadcast_to(x, base.shape), idx, 1)

    bank = {"id": idx, "score": get(base), "direct": get(x), "prior": get(p),
            "extra": get(.2*(one+two)), "invalid": env.get("invalid", np.zeros(len(rows), bool))}
    targets = csr_matrix(encoded(past, {h: i for i, h in enumerate(rows[0].vocabulary)}))
    for key in VIEWS:
        bank[key], bank[key+"_width"] = project(past, rows, targets, p, key, idx)
    if not all(np.isfinite(v).all() for v in bank.values()):
        raise ValueError("non-finite signal")
    return bank


def signature(past, rows, signals, draft):
    verify_split(past, rows)
    return digest({"schema": VERSION, "past": plan(past), "labels": [r.herbs for r in past],
                   "queries": plan(rows), "vocab": digest(past[0].vocabulary),
                   "extractor": digest(Path(__file__).read_text(encoding="utf8")),
                   "arrays": {k: array_hash(x) for k, x in {**signals, **(draft or {})}.items()}})


def cached(folder, past, rows, signals, draft):
    key = signature(past, rows, signals, draft)
    with directory_lock(folder):
        dest = folder / "signals.npz"
        metadata = folder / "signals.json"
        if metadata.exists():
            info = read_json(metadata)
            if info["key"] != key:
                raise ValueError("different reading or query set")
            with np.load(dest, allow_pickle=False) as source:
                bank = dict(source)
            if info["hashes"] != {k: array_hash(v) for k, v in bank.items()}:
                raise ValueError("changed cue signals")
            return bank
        bank = compile_bank(past, rows, signals, draft)
        fd, tmp = tempfile.mkstemp(dir=folder)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez(stream, **bank)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        save_json(metadata, {"key": key, "hashes": {k: array_hash(v) for k, v in bank.items()}})
        return bank
