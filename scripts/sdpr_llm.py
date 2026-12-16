"""Frozen DeepSeek zero-shot and example-RAG predictions on identical inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.agent import MODEL, forecast, magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish, queries
from tcm_evo.caseskills.neighbors import TextIndex
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, directory_lock, save_json


def build_index(train):
    index = defaultdict(list)
    for c in train:
        if c.split != "train":
            raise ValueError("only train examples may enter RAG")
        for cue in c.cues:
            index[cue].append(c)
    return index


def retrieve(index, cues, exclude, n):
    pool = {row.cid: row for cue in cues for row in index[cue] if row.cid not in exclude}
    query = set(cues)

    def similarity(row):
        overlap = len(query.intersection(row.cues))
        return overlap / (len(query) + len(row.cues) - overlap)

    neighbors = sorted(pool.values(), key=lambda r: (-similarity(r), digest(r.cid)))[:n]
    return [[row.cues, row.herbs] for row in neighbors]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--replay", type=Path, help="hash-keyed generated model responses")
    p.add_argument("--arms", nargs="+", choices=["bare", "rag"], default=["bare", "rag"])
    args = p.parse_args()
    rows = load(args.data, args.split, args.texts)
    inputs = queries(rows)
    descriptions = {c.key: c.text for c in rows}
    exclude = {c.cid for c in rows}
    train = load(args.data, "train", args.texts) if "rag" in args.arms else []
    index = TextIndex(train) if train and args.texts else build_index(train)
    with directory_lock(args.out):
        client = Replay(args.replay) if args.replay else magpie(args.out / "cache.sqlite", args.workers)
        try:
            for arm in args.arms:
                def predict(key, arm=arm):
                    cues = inputs[key]
                    if args.texts:
                        examples = []
                        if arm == "rag":
                            neighbors = index.search(descriptions[key], exclude, args.k)
                            examples = [[n.text, n.cues, n.herbs] for n, _ in neighbors]
                        return forecast(client, {"主治": descriptions[key], "关键词": cues}, examples)
                    examples = retrieve(index, cues, exclude, args.k) if arm == "rag" else []
                    return forecast(client, cues, examples)

                rankings = {}
                for i in range(0, len(inputs), 40):
                    batch = list(inputs)[i:i + 40]
                    rankings.update(zip(batch, client.map(predict, batch)))
                    print(arm, len(rankings), len(inputs), client.usage_snapshot(), flush=True)
                publish(args.out / args.split / arm, rows, rankings, model=MODEL, score=not args.predict_only,
                        k=args.k if arm == "rag" else 0, invalid=sum(not r for r in rankings.values()),
                        input_mode="text" if args.texts else "id")
                save_json(args.out / "usage.json", client.usage_snapshot())
        finally:
            client.close()


if __name__ == "__main__":
    main()
