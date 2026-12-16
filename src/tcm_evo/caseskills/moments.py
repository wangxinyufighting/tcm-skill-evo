"""Sufficient statistics for the agent's joint reading skills. No retrieved notes."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from ..io import digest, directory_lock, read_json, save_json
from . import motifs, readings
from .reading_stream import array_hash
from .transfer import encoded, plan, verify_split

VIEWS = ("span", "near", "long")
POWERS = (1, 2, 3, 4, 6)
TOOLS = tuple(v+str(k) for v in VIEWS for k in POWERS) + ("cross",)


def tokens(text, view):
    if view == "long":
        return sorted(motifs.cues(text, "link"))
    if view not in VIEWS:
        raise ValueError("unknown reader")
    return readings.cues(text, "gap" if view == "near" else "span")


def factors(past, queries, view):
    # IDF, vocabulary and the support cutoff are fit on the revealed prefix alone.
    vec = TfidfVectorizer(analyzer=lambda text: tokens(text, view), binary=True, min_df=2, dtype=np.float32)
    try:
        train = vec.fit_transform(c.text for c in past)
    except ValueError as exc:
        if not any(t in str(exc) for t in ("empty vocabulary", "no terms remain")):
            raise
        return csr_matrix((len(past), 0), dtype=np.float32), csr_matrix((len(queries), 0), dtype=np.float32)
    return train, vec.transform(c.text for c in queries)


def reduce_counts(weights, labels_t, ids, p):
    # By the polynomial identity <z,x>**d = <z**(tensor d), x**(tensor d)>.
    # Columns are aggregated over all source cases, including repetitions of a cue.
    mass = weights.sum(1, keepdims=True)
    support = np.take_along_axis((labels_t @ weights.T).T, ids, axis=1)
    return support-mass*p, mass


def compile_moments(past, queries, ids, *, block=256):
    verify_split(past, queries)
    if not queries or len(past) < 2 or block < 1 or len(queries) != len(ids):
        raise ValueError("unaligned queries or insufficient history")
    names = past[0].vocabulary
    if any(c.vocabulary != names for c in [*past, *queries]) or ids.min() < 0 or ids.max() >= len(names):
        raise ValueError("vocabulary mismatch")
    labels = csr_matrix(encoded(past, {h: j for j, h in enumerate(names)}))
    p = np.asarray(labels.mean(0)).ravel()[ids]
    labels_t = labels.T.tocsr()
    bank = {k: np.empty_like(p) for k in TOOLS}
    bank.update({k+"_mass": np.empty((len(ids), 1), np.float32) for k in TOOLS})
    factors_by_view = {k: factors(past, queries, k) for k in VIEWS}
    for j in range(0, len(ids), block):
        subset = slice(j, j+block)
        near = None
        for name, (x, z) in factors_by_view.items():
            similarity = (z[subset] @ x.T).toarray()
            if name == "near":
                near = similarity
            if name == "long":
                mixed = near*similarity*((near+similarity)*.5)
                bank["cross"][subset], bank["cross_mass"][subset] = reduce_counts(
                    mixed, labels_t, ids[subset], p[subset])
                del mixed
            product = similarity.copy()
            for degree in range(1, max(POWERS)+1):
                if degree in POWERS:
                    k = name+str(degree)
                    bank[k][subset], bank[k+"_mass"][subset] = reduce_counts(product, labels_t, ids[subset], p[subset])
                if degree < max(POWERS):
                    product *= similarity
    if not all(np.isfinite(x).all() for x in bank.values()):
        raise ValueError("invalid moments")
    return bank


def signature(past, rows, ids):
    verify_split(past, rows)
    return digest({"past": plan(past), "known": [c.herbs for c in past], "queries": plan(rows),
                   "vocab": past[0].vocabulary, "pool": array_hash(ids),
                   "source": digest(Path(__file__).read_text(encoding="utf8"))})


def cached(folder, past, rows, ids):
    key = signature(past, rows, ids)
    with directory_lock(folder):
        meta = folder / "moments.json"
        path = folder / "moments.npz"
        if meta.exists():
            info = read_json(meta)
            if info["key"] != key:
                raise ValueError("different prefix or candidate pool")
            with np.load(path, allow_pickle=False) as file:
                bank = dict(file)
            if info["hashes"] != {k: array_hash(v) for k, v in bank.items()}:
                raise ValueError("changed moments")
            return bank
        bank = compile_moments(past, rows, ids)
        fd, tmp = tempfile.mkstemp(dir=folder)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **bank)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        save_json(meta, {"key": key, "hashes": {k: array_hash(v) for k, v in bank.items()}})
        return bank
