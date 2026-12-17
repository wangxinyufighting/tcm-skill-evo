"""Study past competition between two candidates, including pairs that both lost or both won."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .transfer import verify_split

READERS = ("item", "rival", "duel", "pairs", "team", "joint", "relative", "pure")


class Encounters:
    """Only already-revealed candidate lists and their outcomes may enter this ledger."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = set()
        self.memory = []

    def check(self, rows, ids):
        if (ids.shape != (len(rows), 20) or ids.dtype.kind not in "iu" or not rows
                or any(row.vocabulary != self.vocab for row in rows) or len({r.cid for r in rows}) != len(rows)
                or self.ids.intersection(r.cid for r in rows)):
            raise ValueError("unmatched candidates or repeated case")
        valid = ids[:, 0] >= 0
        if ((ids[~valid] != -1).any() or (ids[valid] < 0).any() or (ids[valid] >= len(self.vocab)).any()
                or (np.diff(np.sort(ids[valid]), axis=1) == 0).any()):
            raise ValueError("bad ranking")
        return valid

    def add(self, rows, ids, y):
        verify_split(rows, [])
        valid = self.check(rows, ids)
        if y.shape != (len(rows), len(self.vocab)) or not np.isin(y, (0, 1)).all():
            raise ValueError("invalid feedback")
        self.ids.update(r.cid for r in rows)
        if valid.any():
            ranks = ids[valid]
            self.memory.append((ranks, np.take_along_axis(y[valid], ranks, 1)))

    def read(self, rows, ids, depth=20, shrink=30.):
        valid = self.check(rows, ids)
        if not 5 <= depth <= 20 or shrink <= 0:
            raise ValueError("invalid support settings")
        output = {k: np.zeros(ids.shape) for k in READERS}
        if not self.memory or not valid.any():
            return output
        order, hit = (np.vstack(v)[:, :depth] for v in zip(*self.memory, strict=True))
        m, n = len(self.vocab), len(order)
        locs = np.repeat(np.arange(n), depth), order.ravel()

        def matrix(data):
            return csr_matrix((data.ravel(), locs), shape=(n, m))

        present = matrix(np.ones_like(order, dtype=np.float64))
        # Remove mean success by position and each exercise's common difficulty.
        residue = hit-hit.mean(0)
        residue -= residue.mean(1, keepdims=True)
        total = (matrix(residue).T @ present).toarray()
        count = (present.T @ present).toarray()
        marginal = total.diagonal()/(count.diagonal()+shrink)
        own = ids[valid, :, None]
        peer = ids[valid, None, :10]
        base = marginal[own[..., 0]]
        together = count[own, peer]
        joint = total[own, peer]/(together+shrink)
        opposing = total[peer, own]/(together+shrink)
        isolated = (total[own, peer]-marginal[own]*together)/(together+shrink)
        diff = joint-opposing
        mask = own != peer
        opposite = mask & ((np.arange(20)[:, None] < 5) != (np.arange(10) < 5))

        def pool(value, keep=mask):
            return (value*keep).sum(-1)/keep.sum(-1)

        output["item"][valid] = base
        output["rival"][valid] = pool(joint, opposite)
        output["duel"][valid] = pool(diff, opposite)
        output["pairs"][valid] = pool(diff)
        output["team"][valid] = pool(isolated)
        output["joint"][valid] = pool(joint)
        output["relative"][valid] = pool(isolated, opposite)
        output["pure"][valid] = pool(isolated)*(count.diagonal()[own[..., 0]] > 10)
        return output


def reorder(ids, margins, delta, keep):
    score = margins+delta
    if margins.shape != ids.shape or keep.shape != (len(ids),) or not np.isfinite(score).all():
        raise ValueError("invalid scores")
    order = np.argsort(-score, axis=1, kind="stable")
    rank = np.take_along_axis(ids, order, axis=1)
    rank[keep | (ids[:, 0] < 0)] = ids[keep | (ids[:, 0] < 0)]
    return rank
