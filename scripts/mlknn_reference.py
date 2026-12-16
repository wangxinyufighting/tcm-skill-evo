"""Zhang & Zhou's ML-kNN (2007), Fig. 1, with character TF-IDF as the text representation."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.neighbors import TextIndex
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import digest


def closest(scores, exclude, k):
    """Cosine order with row-order tie breaking, including any necessary zero ties."""
    if not 1 <= k < len(scores):
        raise ValueError("insufficient training rows")
    if exclude is not None:
        scores[exclude] = -np.inf
    cutoff = np.partition(scores, -k)[-k]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)
    return np.concatenate([better, tied[:k-len(better)]])


def counts(index, labels, rows, k, block=24):
    membership = {r.cid: i for i, r in enumerate(index.rows)}
    if len(membership) != len(index.rows):
        raise ValueError("repeated training identity")
    for start in range(0, len(rows), block):
        batch = rows[start:start+block]
        q = index.vec.transform(c.text for c in batch)
        sims = (q @ index.matrix).toarray()
        nb = np.array([closest(s, membership.get(c.cid), k) for s, c in zip(sims, batch, strict=True)])
        yield start, labels[nb].sum(axis=1, dtype=np.int32)


def posterior(positive, negative, smoothing=1.):
    if positive.shape != negative.shape or smoothing <= 0 or positive.ndim != 2:
        raise ValueError("invalid conditional counts")
    n1, n0 = positive.sum(1, keepdims=True), negative.sum(1, keepdims=True)
    prior = (smoothing+n1)/(2*smoothing+n1+n0)
    m = positive.shape[1]
    h1 = prior*(smoothing+positive)/(m*smoothing+n1)
    h0 = (1-prior)*(smoothing+negative)/(m*smoothing+n0)
    return h1/(h1+h0)


def fit(train, k=10):
    idx = TextIndex(train)
    vocab = {v: i for i, v in enumerate(train[0].vocabulary)}
    labels = np.zeros((len(train), len(vocab)), np.uint8)
    for i, row in enumerate(train):
        labels[i, [vocab[h] for h in row.herbs]] = 1
    width = k+1
    pos = np.zeros((len(vocab), width), np.int64)
    neg = np.zeros_like(pos)
    offset = width*np.arange(len(vocab))
    for start, seen in counts(idx, labels, train, k):
        observed = labels[start:start+len(seen)].astype(bool)
        slots = seen+offset
        pos += np.bincount(slots[observed], minlength=pos.size).reshape(pos.shape)
        neg += np.bincount(slots[~observed], minlength=neg.size).reshape(neg.shape)
        if start % 4800 == 0:
            print(start, len(train), flush=True)
    if not np.all((pos+neg).sum(1) == len(train)) or not np.array_equal(pos.sum(1), labels.sum(0)):
        raise ValueError("incorrect histogram")
    return idx, labels, posterior(pos, neg)


def predict(model, rows):
    idx, labels, table = model
    vocab = idx.rows[0].vocabulary
    cases = list({c.key: c for c in rows}.values())
    result = {}
    for start, seen in counts(idx, labels, cases, table.shape[1]-1):
        ranks = np.argsort(-table[np.arange(len(vocab)), seen], axis=1, kind="stable")
        for i, order in enumerate(ranks):
            result[cases[start+i].key] = [vocab[j] for j in order[:20]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    exp = args.exp
    train = load(DEFAULT_DATA, "train", exp / "inputs")
    vocab = train[0].vocabulary
    targets = {s: load(DEFAULT_DATA, s, exp / "inputs") for s in ("valid", "test")}
    name = "MLkNN"
    if args.extended:
        targets["unmapped"] = unmapped(exp / "unmapped", vocab, "test", blind=True)
        train = unmapped(exp / "unmapped", vocab, "train") + train
        name = "MLkNN_plus"
    model = fit(train)
    signature = digest([(c.cid, c.key, c.herbs) for c in train])
    for split, rows in targets.items():
        publish(exp / "readings" / name / split, rows, predict(model, rows), k=10, smoothing=1,
                n_train=len(train), train=signature, score=False)
        print(split, len(rows), flush=True)


if __name__ == "__main__":
    main()
