"""Quantify when several positive text cues for one label are parts of the same expression."""
from __future__ import annotations

import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from ..data.dataset import text_key
from .transfer import encoded, verify_split

VIEWS = ("brief", "phrase", "shared", "unique", "weak", "contrary", "repeat_support", "remaining")


def words(text):
    for span in re.findall(r"[\u3400-\u9fff]+", text):
        for start in range(len(span)):
            for size in range(1, min(5, len(span)-start)+1):
                yield span[start:start+size]


def measure(past, auxiliary, rows, indices, *, block=128):
    """Compute one set of histories. Query rows never contribute to support, counts or priors."""
    history = [*past, *auxiliary]
    verify_split(history, rows)
    if not rows or not past or block < 1:
        raise ValueError("need queries and a revealed history")
    names = rows[0].vocabulary
    lookup = {h: i for i, h in enumerate(names)}
    if (any(c.vocabulary != names for c in [*rows, *past]) or len(names) != len(lookup)
            or indices.ndim != 2 or indices.shape[0] != len(rows) or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= len(names)):
        raise ValueError("unmatched candidates")
    if {text_key(c.text) for c in auxiliary}.intersection(text_key(c.text) for c in [*past, *rows]):
        raise ValueError("overlapping auxiliary history")
    out = {key: np.zeros(indices.shape, np.float32) for key in VIEWS}
    vec = CountVectorizer(analyzer=words, binary=True, dtype=np.float32, min_df=2)
    try:
        x = vec.fit_transform(c.text for c in history)
    except ValueError as exc:
        if any(k in str(exc) for k in ("empty vocabulary", "no terms remain", "max_df corresponds")):
            return out
        raise
    y = csr_matrix(encoded(history, lookup))
    q = vec.transform(c.text for c in rows)
    totals = np.asarray(x.sum(0)).ravel()
    prior = np.asarray(y.sum(0)).ravel()/len(history)
    labels = (x.T @ y).tocsr()
    del x, y
    # Only materialize the relevant columns of the phrase table, fitted strictly on history.
    lexicon = vec.get_feature_names_out()
    cols = np.unique(q.indices)
    if not cols.size:
        return out
    table = labels[cols].toarray()
    freq = totals[cols]
    keys = lexicon[cols]
    reverse = {text: i for i, text in enumerate(keys)}
    size = np.fromiter(map(len, keys), dtype=np.int8)
    pairs = np.zeros((len(cols), 4), np.int32)
    for j, key in enumerate(keys):
        if len(key) >= 3:
            # Every constituent pair occurs at least as often as its parent and is present in the query.
            ids = [reverse[key[a:a+2]] for a in range(len(key)-1)]
            pairs[j] = ids+[ids[0]]*(4-len(ids))
    q = q[:, cols].tocsr()
    q.sort_indices()
    for start in range(0, len(rows), block):
        sl = slice(start, start+block)
        j, k = q[sl].nonzero()
        ii = indices[sl][j]
        b, f = prior[ii], freq[k, None]
        raw = table[k[:, None], ii]-f*b
        effect = raw/(f+50.)
        short = size[k, None] <= 2
        for name, val in (("brief", effect*short), ("contrary", -raw/(f+10.)),
                          ("weak", raw*(~short)/(f+200.))):
            np.maximum.at(out[name][sl], j, val)
        use = size[k] >= 3
        if not use.any():
            continue
        jj, kk, ix = j[use], k[use], ii[use]
        positive = effect[use].clip(min=0.)
        peak = out["phrase"][sl]
        np.maximum.at(peak, jj, positive)
        strongest = np.zeros_like(positive)
        for col in pairs[kk].T:
            support = freq[col, None]
            value = (table[col[:, None], ix]-support*prior[ix])/(support+50.)
            np.maximum(strongest, value, out=strongest)
        overlap = np.minimum(positive, strongest)
        # Break ties on the maximum common part, so shared + unique reconstructs the same winning cue.
        np.maximum.at(out["shared"][sl], jj, np.where(positive == peak[jj], overlap, 0.))
        np.add.at(out["repeat_support"][sl], jj, overlap)
        np.add.at(out["remaining"][sl], jj, positive-overlap)
    out["unique"] = out["phrase"]-out["shared"]
    return out
