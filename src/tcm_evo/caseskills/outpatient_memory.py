"""Read a training-only memory by complaint, history, diagnosis, or document form."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .outpatient import patient_check

READERS = ("frequency", "diagnosis", "complaint", "history", "both", "focused", "sharp", "broad",
           "form", "context", "balanced", "nearest", "agreement", "independent")


def normalize(text):
    return re.sub(r"\d+(?:\.\d+)?", "#", re.sub(r"\s+", " ", text)).lower().strip()


def form(text):
    # Punctuation and digit runs only. No dates or record identifiers are used.
    return "^"+re.sub(r"[\u3400-\u9fff]+", "X", re.sub("[a-zA-Z]+", "A", normalize(text)))+"$"


def representation(row, kind):
    if kind == "cc":
        return normalize(row.cc)
    if kind == "hpi":
        return normalize(row.hpi)
    if kind == "form":
        return form(row.cc)+"|"+form(row.hpi)
    if kind == "dx":
        return " ".join("".join(d.split()) for d in row.diagnoses) or "<missing>"
    raise ValueError(kind)


def features(history, query, kind):
    patient_check(history, query)
    form_only, codes = kind == "form", kind == "dx"
    vec = TfidfVectorizer(lowercase=False, binary=True, analyzer="word" if codes else "char",
                          ngram_range=(1, 1) if codes else (1, 4 if form_only else 3),
                          token_pattern=r"(?u)\S+" if codes else None, dtype=np.float32)
    x = vec.fit_transform(representation(r, kind) for r in history)
    test = vec.transform(representation(r, kind) for r in query)
    return x, test


def reliability(history):
    n = Counter(r.patient for r in history)
    return np.asarray([1./n[r.patient] for r in history], np.float32)


def vote(weights, labels, fallback, prior=.02):
    support = weights.sum(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    return ((labels @ weights.T).T+prior*fallback)/(support+prior)


def selected(matrix, k=50):
    n = min(k, matrix.shape[1])
    # Partial selection can split ties arbitrarily. Keep equal-distance items together.
    cut = np.partition(matrix, -n, axis=1)[:, -n:]
    return np.where(matrix >= cut[:, :1], matrix, 0.)


def read(history, y, query, block=160):
    patient_check(history, query)
    if (not history or not query or len(history) != len(y) or y.ndim != 2
            or not y.any(1).all() or not all(c.cc and c.hpi for c in [*history, *query])):
        raise ValueError("incomplete memory")
    labels = csr_matrix(y.T, dtype=np.float32)
    base = y.mean(0).astype(np.float32)
    n = len(query)
    views = {k: np.zeros((n, len(base)), np.float32) for k in READERS}
    views["frequency"][:] = base
    rel = reliability(history)
    similarity = {k: features(history, query, k) for k in ("cc", "hpi", "dx", "form")}
    views["context_size"] = np.zeros((n, 1), np.float32)
    views["similarity"] = np.zeros((n, 1), np.float32)
    views["concentration"] = np.zeros((n, 1), np.float32)
    views["echo"] = np.array([[float(normalize(r.hpi).startswith(normalize(r.cc)))] for r in query], np.float32)
    views["length"] = np.array([[len(normalize(r.hpi))] for r in query], np.float32)
    for start in range(0, n, block):
        part = slice(start, start+block)
        c, h, d, s = ((q[part] @ x.T).toarray().clip(0., 1.) for x, q in similarity.values())
        both = .65*h+.25*c+.1*d
        focused = both**4
        context = (.55*h+.2*c+.1*d+.15*s)**5
        views["context_size"][part] = (d > .999).sum(1, keepdims=True)
        views["similarity"][part] = both.max(1, keepdims=True)
        views["concentration"][part] = (focused @ rel)[:, None]/(.001+focused.sum(1, keepdims=True))
        for name, scores in (("diagnosis", d**4), ("complaint", c**4), ("history", h**4),
                             ("both", both**2), ("focused", focused), ("sharp", both**8),
                             ("broad", both), ("form", s**6), ("context", context),
                             ("balanced", rel*focused), ("nearest", selected(both)**2),
                             ("agreement", (c*h)**2), ("independent", .5*c**4+.5*h**4)):
            views[name][part] = vote(scores, labels, base)
    return views


def top(score):
    # Consensus on tied probabilities uses a fixed public vocabulary, not observed test frequencies.
    return np.argsort(-score, axis=1, kind="stable")[:, :20].astype(np.int16)
