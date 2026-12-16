"""A vocabulary of case-derived text readings and symptom-conditioned co-label counts."""
from __future__ import annotations

import hashlib
import os
import tempfile
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ..io import digest, directory_lock, read_json, save_json
from .credit import evidence, incidence
from .program import triggers
from .transfer import encoded, plan, verify_split

MODES = ("span", "gap", "half")
BOOKS = ("original", "pooled", "outside")
SCHEMA = 1


def cues(text: str, mode: str):
    if mode == "span":
        return [t for t in triggers(text, ()) if t.startswith("T")]
    s = "".join(c for c in text if "\u3400" <= c <= "\u9fff")
    if mode == "gap":
        # Shared across distances: a pair can match an adjacent or interrupted expression.
        return sorted({s[i]+s[i+d] for d in (1, 2, 3) for i in range(len(s)-d)})
    if mode == "half":
        return sorted({str(int(i*2/len(s))) + s[i:i+n] for n in (1, 2, 3)
                       for i in range(len(s)-n+1)})
    raise ValueError("unknown reading")


def indicator(rows, idx, mode):
    columns, ends = array("i"), array("i", [0])
    for c in rows:
        columns.extend(idx[t] for t in cues(c.text, mode) if t in idx)
        ends.append(len(columns))
    return csr_matrix((np.ones(len(columns), np.float32), columns, ends), shape=(len(rows), len(idx)))


def read(past, incoming, mode, *, chunk=24):
    """Use the same three overlap corrections for all readings. Do not index source cases at inference."""
    verify_split(past, incoming)
    if not past or mode not in MODES or chunk <= 0:
        raise ValueError("empty book or invalid reading")
    idx = {h: i for i, h in enumerate(past[0].vocabulary)}
    shape = (len(incoming), len(idx))
    delta = np.empty(shape, np.float32)
    targets = encoded(past, idx)
    prior = (targets.sum(0)+.1)/(len(past)+1)
    if mode == "span":
        z = None
        for sl, ids, tables in evidence(past, {c.cid for c in past}, idx, chunk=chunk):
            if z is None:
                z = incidence(incoming, ids)
                width = np.asarray(z.sum(1))
            delta[:, sl] = (z @ tables[-1])/np.sqrt(width+2)
    else:
        freq = Counter(t for c in past for t in cues(c.text, mode))
        ids = {t: i for i, t in enumerate(sorted(t for t, n in freq.items() if n >= 2))}
        del freq
        x = indicator(past, ids, mode)
        z = indicator(incoming, ids, mode)
        del ids
        width = np.asarray(z.sum(1))
        scale = 1 / np.sqrt(np.asarray(x.sum(1))+2)
        w = 6*scale
        support = x.T @ w
        diag = (x.T @ (w*scale))*(1-support/w.sum())
        for j in range(0, len(idx), chunk):
            sl = slice(j, j+chunk)
            wy = w*targets[:, sl]
            raw = x.T @ wy - support*(wy.sum(0)/w.sum())
            value = raw/(support+6)
            for _ in range(3):
                estimate = (x @ value)*scale
                centered = estimate - (w*estimate).sum(0)/w.sum()
                explained = x.T @ (w*centered) - diag*value
                value = (raw - .35*explained)/(support+6)
            delta[:, sl] = (z @ value)/np.sqrt(width+2)
    if not np.isfinite(delta).all() or np.max(np.abs(delta), initial=0.) > 8:
        raise ValueError("unstable cue arithmetic")
    return {"prior": prior, "width": width, "change": delta}


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else (
            hashlib.sha256(f.read()).hexdigest())


def prepare(folder: Path, name, past, incoming, mode):
    verify_split(past, incoming)
    key = digest([SCHEMA, mode, plan(past), [c.herbs for c in past], plan(incoming), past[0].vocabulary])
    directory = folder / name
    file = directory / f"{mode}.npz"
    meta = directory / f"{mode}.json"
    with directory_lock(directory):
        if meta.exists():
            if read_json(meta) != {"inputs": key, "sha256": _sha(file)}:
                raise ValueError("changed evidence inputs or cached values")
        else:
            values = read(past, incoming, mode)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".npz.tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    np.savez(f, **values)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, file)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            save_json(meta, {"inputs": key, "sha256": _sha(file)})
    print(name, mode, len(past), len(incoming), flush=True)
    return file


def books(original, outside):
    yield "original", original
    if outside:
        yield "pooled", outside + original
        yield "outside", outside


def compile_books(folder, original, outside, incoming):
    return {f"{name}_{mode}": prepare(folder, name, past, incoming, mode)
            for name, past in books(original, outside) for mode in MODES}


def hydrate(files, subset):
    terms = {}
    for name, path in files.items():
        with np.load(path, allow_pickle=False) as archive:
            terms[name] = archive["change"][subset]
            if name.endswith("_span"):
                prefix = name.split("_")[0]
                terms[prefix+"_prior"] = archive["prior"]
                terms[prefix+"_width"] = archive["width"][subset]
    return terms


def draft_terms(rows, drafts, vocab):
    idx = {h: i for i, h in enumerate(vocab)}
    linear = np.zeros((len(rows), len(vocab)), np.float32)
    reciprocal = np.zeros_like(linear)
    invalid = np.zeros(len(rows), bool)
    for i, c in enumerate(rows):
        if c.key not in drafts:
            continue
        if not drafts[c.key]:
            invalid[i] = True
        for j, h in enumerate(drafts[c.key][:20]):
            if h in idx:
                linear[i, idx[h]], reciprocal[i, idx[h]] = (20-j)/20, 1/(1+j)
    return {"linear": linear, "reciprocal": reciprocal, "invalid": invalid}


def associations(past, incoming, anchor):
    """Only aggregated training counts. No item retrieved, no query-query co-occurrence.

    For each matching ordered symptom group, condition the label counts on each of
    five provisional anchors and shrink the resulting mean toward the group rate.
    """
    verify_split(past, incoming)
    idx = {h: i for i, h in enumerate(past[0].vocabulary)}
    if anchor.shape != (len(incoming), len(idx)):
        raise ValueError("mismatched anchor forecasts")
    y = encoded(past, idx)
    prior = (y.sum(0)+.1)/(len(past)+1)
    bank, lookup = defaultdict(list), defaultdict(list)
    for i, c in enumerate(past):
        if c.cues:
            bank[c.group].append(i)
    for i, c in enumerate(incoming):
        if c.cues:
            lookup[c.group].append(i)
    support = np.zeros((len(incoming), 1), np.float32)
    avg = np.broadcast_to(prior, anchor.shape).copy()
    conditioned = avg.copy()
    for key, indices in lookup.items():
        n = len(bank[key])
        if n == 0:
            continue
        sub = y[bank[key]]
        support[indices] = n
        avg[indices] = (sub.sum(0)+12*prior)/(n+12)
        top = np.argsort(-anchor[indices], axis=1, kind="stable")[:, :5]
        anchors, inverse = np.unique(top, return_inverse=True)
        joint = sub[:, anchors].T @ sub
        lookup_ids = inverse.reshape(top.shape)
        count = joint[lookup_ids].mean(1)
        matched = sub[:, anchors].sum(0)[lookup_ids].mean(1, keepdims=True)
        conditioned[indices] = (count+10*avg[indices])/(matched+10)
    return {"support": support, "average": avg, "conditioned": conditioned}
