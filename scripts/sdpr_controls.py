"""Strong frequency, retrieval, and trained text controls. Never imported by the agent."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.neighbors import TextIndex


def id_controls(train, queries):
    joint, singles = defaultdict(Counter), defaultdict(Counter)
    joint_n, n, total = Counter(), Counter(), Counter()
    for c in train:
        joint[c.group].update(c.herbs)
        joint_n[c.group] += 1
        total.update(c.herbs)
        for cue in c.cues:
            singles[cue].update(c.herbs)
            n[cue] += 1
    most = [h for h, _ in total.most_common(20)]
    yield "popular", {key: most for key in queries}
    shrunk, lift = {}, {}
    for key, c in queries.items():
        scores, adjusted = {}, {}
        for h, count in total.items():
            prior = count / len(train)
            rates = [(singles[s][h] + 30*prior) / (n[s]+30) for s in c.cues]
            mean = sum(rates) / len(rates)
            hits = joint[c.group][h]
            scores[h] = (hits + 30 * mean) / (joint_n[c.group]+30)
            adjusted[h] = mean * (1+hits/10)
            if len(rates) > 1:
                adjusted[h] = np.prod(rates)**(1.4/len(rates)) / prior**0.4 * (1+hits/10)
        shrunk[key] = sorted(scores, key=scores.get, reverse=True)[:20]
        lift[key] = sorted(adjusted, key=adjusted.get, reverse=True)[:20]
    yield "sym_shrink", shrunk
    yield "sym_lift", lift


def knn(train, queries, index):
    results = {10: {}, 50: {}}
    excluded = {r.cid for r in queries.values()}
    for key, c in queries.items():
        neighbors = index.search(c.text, excluded, 50)
        for k, rankings in results.items():
            votes = Counter()
            for row, sim in neighbors[:k]:
                for h in row.herbs:
                    votes[h] += sim ** 2
            rankings[key] = [h for h, _ in votes.most_common(20)]
    for k, rankings in results.items():
        yield f"text_knn{k}", rankings


def regression(train, queries, index):
    from sklearn.linear_model import LogisticRegression

    x = index.matrix.T.tocsr()
    z = index.vec.transform(c.text for c in queries.values())
    vocab = train[0].vocabulary
    scores = np.empty((len(queries), len(vocab)))
    targets = defaultdict(list)
    for i, c in enumerate(train):
        for h in c.herbs:
            targets[h].append(i)
    for j, h in enumerate(vocab):
        y = np.zeros(len(train), dtype=np.int32)
        y[targets[h]] = 1
        if y.sum() == 0:
            scores[:, j] = -np.inf
            continue
        # Solve independent one-vs-rest binary objectives without a large dense label tensor.
        model = LogisticRegression(solver="liblinear", C=4, random_state=42, tol=0.001)
        model.fit(x, y)
        scores[:, j] = model.decision_function(z)
        if j % 100 == 0:
            print("logistic", j, flush=True)
    return {key: [vocab[j] for j in np.argsort(-s, kind="stable")[:20]]
            for key, s in zip(queries, scores)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--arms", nargs="+", choices=["id", "knn", "lr"], default=["id", "knn", "lr"])
    args = p.parse_args()
    train, rows = [load(args.data, split, args.texts) for split in ("train", args.split)]
    queries = {c.key: c for c in rows}
    out = args.out / args.split
    if "id" in args.arms:
        for name, rank in id_controls(train, queries):
            publish(out / name, rows, rank)
    if "knn" in args.arms or "lr" in args.arms:
        index = TextIndex(train)
        if "knn" in args.arms:
            for name, rank in knn(train, queries, index):
                publish(out / name, rows, rank)
        if "lr" in args.arms:
            publish(out / "text_lr", rows, regression(train, queries, index))


if __name__ == "__main__":
    main()
