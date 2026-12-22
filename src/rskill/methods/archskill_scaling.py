"""S1 offline prescription clustering and query-only retrieval. No external clients."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math
from time import perf_counter_ns

import numpy as np
from scipy import sparse

SEED = 42
ROUTERS = ("router_centroid", "card_text_tfidf", "cascade16")


@dataclass(frozen=True)
class Policy:
    tau_assign: float = .34
    tau_new: float = .25
    tau_drift: float = .60
    backbone: int = 8
    m_min: int = 4
    min_pair: float = .24
    cohesion: float = .27
    overload: int = 96
    split_interval: int = 32
    split_below: float = .34
    min_child: int = 8
    pool_window: int = 1024
    refresh_wait: int = 4


def terms(text: str):
    if type(text) is not str:
        raise TypeError("only plain clinical strings are accepted")
    return tuple(dict.fromkeys(text[i:i+2] for i in range(len(text)-1)
                               if text[i].isalnum() and text[i+1].isalnum())) or (text.strip()[:1],)


def tokens(text):
    return round(sum(1 if ord(ch) > 127 else .1 if ch.isspace() else .35 for ch in text))


def unit(x):
    if sparse.issparse(x):
        x = x.tocsr().astype(np.float32, copy=False)
        norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        return x.multiply((1 / np.maximum(norm, 1e-8))[:, None]).tocsr()
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def csr(rows, width):
    indptr = [0]
    idx, val = [], []
    for row in rows:
        if isinstance(row, Counter):
            idx.extend(row.keys())
            val.extend(row.values())
        else:
            idx.extend(row)
            val.extend([1] * len(row))
        indptr.append(len(idx))
    return sparse.csr_matrix((np.array(val, np.float32), np.array(idx, np.int32),
                              np.array(indptr, np.int32)), shape=(len(rows), width))


def combine(labels, k):
    return sparse.csr_matrix((np.ones(len(labels), np.float32), (labels, np.arange(len(labels)))),
                             shape=(k, len(labels)))


def kmeans(x, k, seed=SEED, rounds=12):
    """Lloyd L2 on normalized rows, single seeded initialization, farthest empty repair."""
    n = x.shape[0]
    if not 0 < k <= n:
        raise ValueError("invalid card count")
    centers = x[np.random.default_rng(seed).choice(n, k, replace=False)]
    if sparse.issparse(centers):
        centers = centers.toarray()
    last = None
    for _ in range(rounds):
        sim = x @ centers.T
        sim -= (centers*centers).sum(axis=1)*.5
        labs = sim.argmax(axis=1)
        size = np.bincount(labs, minlength=k)
        if size.min() == 0:
            worst = iter(np.argsort(sim[np.arange(n), labs], kind="stable"))
            for j in np.flatnonzero(size == 0):
                i = next(i for i in worst if size[labs[i]] > 1)
                size[labs[i]] -= 1
                labs[i] = j
                size[j] = 1
        if np.array_equal(last, labs):
            break
        last = labs
        centers = combine(labs, k) @ x
        if sparse.issparse(centers):
            centers = centers.toarray()
        centers /= size[:, None]
    return labs, centers


def yspace(sets):
    vocab = sorted(set().union(*sets))
    code = {h: j for j, h in enumerate(vocab)}
    y = csr([tuple(code[h] for h in s) for s in sets], len(vocab))
    idf = np.log((1 + len(sets))/(1 + np.asarray(y.sum(axis=0)).ravel())) + 1
    return vocab, y, unit(y.multiply(idf))


def jac(a, b):
    return (a & b).bit_count() / max(1, (a | b).bit_count())


def cohesion(bits):
    return sum(jac(a, b) for a, b in combinations(bits, 2)) / max(1, math.comb(len(bits), 2))


class Card:
    def __init__(self, uid):
        self.uid = uid
        self.ids = []
        self.x = Counter()
        self.y = Counter()
        self.top = []
        self.bits = self.core = 0
        self.version = set()
        self.refreshed = 0

    def update(self, stream, i):
        self.ids.append(i)
        self.x.update(stream.features[i])
        self.y.update(stream.herbs[i])
        self.top = sorted(self.y, key=lambda h: (-self.y[h], h))[:15]
        self.bits = stream.mask(self.top)
        self.core = stream.mask(self.top[:stream.p.backbone])

    def refresh(self, p):
        self.version = set(self.top[:p.backbone])
        self.refreshed = len(self.ids)

    def match(self, y):
        return ((self.bits & y).bit_count() + (self.core & y).bit_count()) / max(
            1, (self.bits | y).bit_count() + self.core.bit_count())


class Online:
    """State persists across all checkpoints. Only one initial full partition."""
    def __init__(self, n0, k=30, p=Policy()):
        self.n0, self.k, self.p = n0, k, p
        self.lex, self.hmap = {}, {}
        self.features, self.herbs, self.bits = [], [], []
        self.cards, self.pool, self.middle, self.events = [], {}, [], []
        self.uid = 0
        self.last = Counter()
        self.initializations = 0

    def mask(self, herbs):
        return sum(1 << self.hmap[h] for h in herbs)

    def new_card(self, ids):
        card = Card(self.uid)
        self.uid += 1
        for i in ids:
            card.update(self, i)
        card.refresh(self.p)
        return card

    def split(self, card, pos, n):
        m, p = len(card.ids), self.p
        if m < p.overload or (m - p.overload) % p.split_interval:
            return False
        sample = np.linspace(0, m-1, min(m, 32), dtype=int)
        disp = cohesion([self.bits[card.ids[j]] for j in sample])
        if disp >= p.split_below:
            return False
        _, _, local = yspace([self.herbs[j] for j in card.ids])
        labs, _ = kmeans(local, 2, SEED + n)
        if np.bincount(labs).min() < p.min_child:
            return False
        children = [self.new_card([i for i, lab in zip(card.ids, labs) if lab == g]) for g in (0, 1)]
        self.cards[pos:pos+1] = children
        self.events.append(dict(n=n, op="split", parent=card.uid, children=[c.uid for c in children],
                                support=[len(c.ids) for c in children], mean_j=disp))
        return True

    def novelty(self, i):
        p, b = self.p, self.bits[i]
        self.pool[i] = b
        candidates = []
        for j in reversed(self.pool):
            if j == i:
                continue
            if i-j > p.pool_window:
                break
            score = jac(b, self.pool[j])
            if score >= p.min_pair:
                candidates.append((-score, j))
        if len(candidates) < p.m_min-1:
            return
        ids = sorted([i] + [j for _, j in sorted(candidates)[:p.m_min-1]])
        score = cohesion([self.pool[j] for j in ids])
        if score >= p.cohesion:
            card = self.new_card(ids)
            self.cards.append(card)
            for j in ids:
                del self.pool[j]
            self.events.append(dict(n=i+1, op="add", uid=card.uid, members=ids, mean_j=score))

    def observe(self, text, herbs, split="train"):
        if split != "train":
            raise ValueError("non-training update")
        i = len(self.herbs)
        hs = tuple(sorted(set(herbs)))
        self.herbs.append(hs)
        self.features.append(tuple(self.lex.setdefault(t, len(self.lex)) for t in terms(text)))
        for h in hs:
            self.hmap.setdefault(h, len(self.hmap))
        b = self.mask(hs)
        self.bits.append(b)
        if i+1 <= self.n0:
            if i+1 == self.n0:
                _, _, z = yspace(self.herbs)
                labels, _ = kmeans(z, self.k)
                self.cards = [self.new_card(np.flatnonzero(labels == g).tolist()) for g in range(self.k)]
                self.initializations += 1
            return
        sim, pos = max((c.match(b), -j) for j, c in enumerate(self.cards))
        if sim < self.p.tau_new:
            self.novelty(i)
        elif sim < self.p.tau_assign:
            self.middle.append(i)
        else:
            pos = -pos
            c = self.cards[pos]
            c.update(self, i)
            if self.split(c, pos, i+1):
                return
            core = set(c.top[:self.p.backbone])
            drift = len(core & c.version) / max(1, len(core | c.version))
            if drift < self.p.tau_drift and len(c.ids)-c.refreshed >= self.p.refresh_wait:
                c.refresh(self.p)
                self.events.append(dict(n=i+1, op="refine", uid=c.uid, backbone_j=drift))

    def audit(self):
        count = Counter(e["op"] for e in self.events)
        now = Counter(add_llm_trigger=count["add"], split_events=count["split"],
                      split_llm_trigger=count["split"]*2, refine_refresh=count["refine"],
                      refine_llm_trigger=count["refine"])
        now["updates"] = now["add_llm_trigger"] + now["split_llm_trigger"] + now["refine_refresh"]
        stage = {k: v-self.last[k] for k, v in now.items()}
        self.last = now
        covered = [j for c in self.cards for j in c.ids] + list(self.pool) + self.middle
        if (sorted(covered) != list(range(len(self.herbs))) or self.initializations != 1
                or len(self.cards) != self.k+count["add"]+count["split"]):
            raise ValueError("online accounting mismatch")
        return dict(init=self.k, cumulative=dict(now), stage=stage, including_init=self.k+now["updates"],
                    n_cards=len(self.cards), pool=len(self.pool), middle=len(self.middle),
                    unassigned=len(self.pool)+len(self.middle), per_case_reference=len(self.herbs))


def rank(matrix, k):
    return np.argsort(-matrix, axis=1, kind="stable")[:, :k]


def list15(matrix):
    idx = rank(matrix, 15)
    return [[int(j) for j in row if matrix[i, j] > 0] for i, row in enumerate(idx)]


def proxies(counts, idf, words):
    # Serialized cue section; pure text routing receives this list of strings alone.
    out = []
    for i in range(counts.shape[0]):
        a, b = counts.indptr[i:i+2]
        cols, freq = counts.indices[a:b], counts.data[a:b]
        pick = np.lexsort((cols, -freq*idf[cols]))[:120]
        out.append(" ".join(words[cols[j]] for j in pick))
    return out


def text_index(documents, queries):
    lex = {}
    rows = [tuple(lex.setdefault(t, len(lex)) for t in s.split()) for s in documents]
    x = csr(rows, len(lex))
    idf = np.log((1+len(rows))/(1+np.asarray(x.sum(axis=0)).ravel())) + 1
    q = csr([tuple(lex[t] for t in terms(s) if t in lex) for s in queries], len(lex))
    return unit(x.multiply(idf)), unit(q.multiply(idf))


def retrieve(q, memory, mode, tq=None, tm=None):
    """Return ranked indices, scores, latency samples. Inputs contain no identifiers or gold."""
    def step(x, t):
        if mode == "card_text_tfidf":
            sims = (t @ tm).toarray()
        else:
            sims = (x @ memory).toarray()
        if mode == "cascade16":
            shortlist = rank(sims, 16)
            # Sparse gather of exactly the shortlisted text columns.
            reranked = np.empty(shortlist.shape, dtype=np.float32)
            for i, picked in enumerate(shortlist):
                reranked[i] = (sims[i, picked] + (t[i] @ tm_csc[:, picked]).toarray()[0])*.5
            # Stable tie by global ordinal.
            order = np.lexsort((shortlist, -reranked), axis=1)[:, :2]
            return np.take_along_axis(shortlist, order, 1), np.take_along_axis(reranked, order, 1)
        ids = rank(sims, 2)
        return ids, np.take_along_axis(sims, ids, axis=1)

    if mode not in ROUTERS:
        raise ValueError("invalid router")
    memory = memory.T.tocsr() if mode != ROUTERS[1] else None
    if mode in ROUTERS[1:]:
        tm = tm.T.tocsr()
    if mode == "cascade16":
        tm_csc = tm.tocsc()
    ids, values = step(q, tq)
    samples = []
    for i in range(min(65, q.shape[0])):
        x, t = q[i], tq[i] if tq is not None else None
        start = perf_counter_ns()
        found, _ = step(x, t)
        elapsed = (perf_counter_ns() - start) / 1e6
        if not np.array_equal(found[0], ids[i]):
            raise ValueError("batch vs singleton mismatch")
        if i:
            samples.append(elapsed)
    return ids, values, dict(samples=len(samples), mean_ms=float(np.mean(samples)),
                             p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def projected(x):
    # Seeded CountSketch keeps the text k-means center matrix bounded even at C=900.
    rng = np.random.default_rng(SEED)
    dim = 96
    d = x.shape[1]
    proj = sparse.csr_matrix((rng.choice([-1., 1.], d).astype(np.float32),
                              (np.arange(d), rng.integers(dim, size=d))), shape=(d, dim))
    return unit((x @ proj).toarray())


def weighted_votes(idx, sims, y):
    weights = np.maximum(sims, .0001)
    scores = np.zeros((len(idx), y.shape[1]), np.float32)
    for j in range(idx.shape[1]):
        scores += y[idx[:, j]] * weights[:, j:j+1]
    return list15(scores)


class Node:
    """Snapshot features and models for one prefix. Queries are plain strings."""
    def __init__(self, stream, queries):
        self.s = stream
        self.n = len(stream.herbs)
        self.queries = queries
        self.words = list(stream.lex)
        self.vocab, self.y, self.z = yspace(stream.herbs)
        self.code = {h: j for j, h in enumerate(self.vocab)}
        self.x = csr(stream.features, len(stream.lex))
        query = csr([tuple(stream.lex[t] for t in terms(q) if t in stream.lex)
                     for q in queries], len(stream.lex))
        self.idf = np.log((self.n+1)/(1+np.asarray(self.x.sum(axis=0)).ravel())) + 1
        self.q = unit(query.multiply(self.idf))
        self.train = unit(self.x.multiply(self.idf))

    def arch(self, k=None):
        if k is None:
            cards = self.s.cards
            k = len(cards)
            cx = csr([c.x for c in cards], len(self.words))
            cy = csr([Counter({self.code[h]: v for h, v in c.y.items()}) for c in cards],
                     len(self.vocab)).toarray()
            sizes = np.array([len(c.ids) for c in cards])
        else:
            labels, _ = kmeans(self.z, k)
            agg = combine(labels, k)
            cx, cy = (agg @ self.x).tocsr(), (agg @ self.y).toarray()
            sizes = np.bincount(labels)
        cues = proxies(cx, self.idf, self.words)
        centers = unit(cx.multiply(self.idf))
        tm, tq = text_index(cues, self.queries)
        # Fixed card budget. Only the displayed 30 herbs participate in voting.
        probs = cy / sizes[:, None].astype(np.float32)
        cand = rank(probs, 30)
        top = np.zeros_like(probs)
        np.put_along_axis(top, cand, np.take_along_axis(probs, cand, 1), 1)
        costs = []
        for i, doc in enumerate(cues):
            lines = [f"证据数{sizes[i]} 症状词 {doc}\n"]
            for j in cand[i]:
                if not cy[i, j]:
                    continue
                lines.append(f"{self.vocab[j]}({int(cy[i,j])}/{sizes[i]}) ")
            cost = tokens("".join(lines))
            if cost > 1150:
                raise ValueError("card over budget")
            costs.append(cost)
        methods = {}
        for router in ROUTERS[:3 if k >= 100 else 2]:
            ids, sim, ms = retrieve(self.q, centers if router != ROUTERS[1] else None, router, tq, tm)
            methods[router] = dict(indices=ids.tolist(), pred=weighted_votes(ids, sim, top),
                                   estimates=np.array(costs)[ids].sum(axis=1).tolist(), timing=ms)
        return dict(c=k, proto=list15(top), routers=methods)

    def baselines(self, train, stress=False):
        # A case text budget counts training context only.
        sizes = np.array([tokens(r["text"] + "\n" + "、".join(r["herbs"])) for r in train])
        results = {}
        sketch = projected(self.train)
        for name, k in (("Casebook-25", 25), ("Casebook-5%", math.ceil(self.n/20))):
            if stress and name != "Casebook-25":
                continue
            lab, centers = kmeans(sketch, k)
            reps = []
            for j in range(k):
                ids = np.flatnonzero(lab == j)
                reps.append(int(ids[np.argmax(sketch[ids] @ centers[j])]))
            reps.sort()
            sim = (self.q @ self.train[reps].T).toarray()
            ids = rank(sim, 1)
            proto = [[self.code[h] for h in train[i]["herbs"][:15]] for i in reps]
            results[name] = dict(c=k, proto=proto, indices=ids.tolist(),
                                 pred=[proto[j] for j in ids[:, 0]], estimates=[int(sizes[reps].sum())]*len(ids))
        if stress:
            return results
        trans = self.train.T.tocsr()
        neighbors, scores = [], []
        for a in range(0, len(self.queries), 64):
            sim = (self.q[a:a+64] @ trans).toarray()
            idx = rank(sim, 10)
            neighbors.append(idx)
            scores.append(np.take_along_axis(sim, idx, 1))
        y = self.y.toarray()
        for name, k in (("Case-RAG-5", 5), ("kNN-10", 10)):
            idx, sims = np.vstack(neighbors)[:, :k], np.vstack(scores)[:, :k]
            costs = sizes[idx].sum(axis=1).tolist() if k == 5 else [0]*len(idx)
            results[name] = dict(c=self.n, indices=idx.tolist(), pred=weighted_votes(idx, sims, y),
                                 estimates=costs)
        return results
