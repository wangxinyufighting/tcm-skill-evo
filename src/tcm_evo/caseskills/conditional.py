"""Conditional phrase evidence from revealed prescriptions. Each cue is compared within an ID group."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from ..data.dataset import text_key
from .fragments import words
from .transfer import encoded, verify_split

STRENGTHS = (2, 20)
VIEWS = ("within", "global", "difference")
READS = ("peak", "valley", "mean", "single")


def contrast(history, rows, ids):
    verify_split(history, rows)
    if not history or not rows:
        raise ValueError("empty input")
    vocab = rows[0].vocabulary
    if (ids.ndim != 2 or ids.shape != (len(rows), 20) or ids.dtype.kind not in "iu"
            or ids.min() < -1 or ids.max() >= len(vocab) or any(c.vocabulary != vocab for c in [*history, *rows])):
        raise ValueError("invalid inputs")
    out = {f"{view}_{key}_{s}": np.zeros(ids.shape, np.float32)
           for s in STRENGTHS for view in VIEWS for key in READS}
    out["n"] = np.zeros((len(rows), 1), np.int32)
    known = {text_key(r.text) for r in history}
    out["repeat"] = np.array([text_key(r.text) in known for r in rows])
    vec = CountVectorizer(analyzer=words, binary=True, dtype=np.float32)
    x = vec.fit_transform(r.text for r in history)
    q = vec.transform(r.text for r in rows).tocsr()
    q.sort_indices()
    labels = csr_matrix(encoded(history, {h: i for i, h in enumerate(vocab)}))
    # For the memory of an ID group, a ubiquitous ID string carries no contrast.
    global_count = np.asarray(x.sum(axis=0)).ravel()
    global_rates = np.asarray(labels.sum(axis=0)).ravel()/len(history)
    columns = np.unique(q.indices)
    y = (x[:, columns].T @ labels).tocsr().toarray()
    token_length = np.array([len(t) for t in vec.get_feature_names_out()[columns]])
    q = q[:, columns].tocsr()
    q.sort_indices()
    x = x[:, columns].tocsr()
    global_count = global_count[columns]
    groups, studies = defaultdict(list), defaultdict(list)
    for i, r in enumerate(history):
        groups[r.cues].append(i)
    for j, r in enumerate(rows):
        if not out["repeat"][j] and ids[j, 0] >= 0:
            studies[r.cues].append(j)
    for key, indices in studies.items():
        past = groups[key]
        out["n"][indices] = len(past)
        tokens = np.unique(q[indices].indices)
        if len(past) < 2 or not len(tokens):
            continue
        local = x[past][:, tokens]
        members = labels[past]
        count = np.asarray(local.sum(axis=0)).ravel()
        local_y = (local.T @ members).toarray()
        rates = np.asarray(members.sum(axis=0)).ravel()/len(past)
        j, k = q[indices][:, tokens].nonzero()
        use = (count[k] > 0) & (count[k] < len(past))
        j, k = np.asarray(indices)[j[use]], k[use]
        if not len(j):
            continue
        features, tags = tokens[k], ids[j]
        nc = count[k, None]
        ng = global_count[features, None]
        numerator = local_y[k[:, None], tags]-nc*rates[tags]
        reference = y[features[:, None], tags]-ng*global_rates[tags]
        denom = np.bincount(j, minlength=len(rows))[j, None]
        for s in STRENGTHS:
            a, b = numerator/(nc+s), reference/(ng+s)
            for name, values in zip(VIEWS, (a, b, a-b), strict=True):
                np.maximum.at(out[f"{name}_peak_{s}"], j, values)
                np.minimum.at(out[f"{name}_valley_{s}"], j, values)
                np.add.at(out[f"{name}_mean_{s}"], j, values/denom)
                keep = token_length[features] == 1
                np.maximum.at(out[f"{name}_single_{s}"], j[keep], values[keep])
    return out
