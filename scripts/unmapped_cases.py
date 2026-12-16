"""Prepare and forecast PTM indications falling outside every supplied symptom keyword."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from credit_case_skills import controls
from forward_case_skills import drafts

from tcm_evo.caseskills.agent import MODEL, forecast, magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, mapping, publish
from tcm_evo.caseskills.evolve import draft_question
from tcm_evo.caseskills.neighbors import TextIndex
from tcm_evo.caseskills.transfer import outside_partition
from tcm_evo.caseskills.unmapped import prepare, unmapped
from tcm_evo.io import directory_lock, save_json


def rag(train, rows, root, workers):
    idx = TextIndex(train)
    excluded = {c.cid for c in rows}
    client = magpie(root / "rag.sqlite", workers=workers)

    def predict(c):
        neighbors = idx.search(c.text, excluded, 8)
        return forecast(client, draft_question(c), [[n.text, n.cues, n.herbs] for n, _ in neighbors])

    try:
        ranks = {}
        unique = list({c.key: c for c in rows}.values())
        for i in range(0, len(unique), 64):
            batch = unique[i:i+64]
            ranks.update(zip((c.key for c in batch), client.map(predict, batch), strict=True))
            print("rag", len(ranks), len(unique), flush=True)
        publish(root / "rag", rows, ranks, score=False, model=MODEL, k=8, input_mode="text",
                invalid=sum(not r for r in ranks.values()), n_train=len(train))
        save_json(root / "rag_usage.json", client.usage_snapshot())
    finally:
        client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["prepare", "drafts", "controls", "rag", "practice"])
    p.add_argument("--ptm", type=Path, default=Path("data/raw/PTM/data"))
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--replay", type=Path, help="hash-keyed training drafts only")
    p.add_argument("--split", choices=["valid", "test", "unmapped"], default="unmapped")
    args = p.parse_args()
    if args.replay and args.job != "practice":
        p.error("--replay is only for the training practice cohort")
    base = args.exp / "unmapped"
    root = base / args.split
    if args.job == "prepare":
        print(prepare(args.ptm, DEFAULT_DATA, base))
        return
    vocab = mapping(DEFAULT_DATA / "herb_mapping.txt")
    if args.job == "practice":
        _, future = outside_partition(unmapped(base, vocab, "train", blind=True))
        with directory_lock(base / "practice"):
            drafts(future, base / "practice", args.workers, args.replay)
        return
    rows = (unmapped(base, vocab, "test", blind=True) if args.split == "unmapped"
            else load(DEFAULT_DATA, args.split, args.exp / "inputs"))
    if args.job == "drafts":
        if args.split != "unmapped":
            p.error("reuse original SDPR bare predictions")
        with directory_lock(root / "bare"):
            drafts(rows, root, args.workers)
        return
    # No evaluation labels are decoded by any of the supervised or retrieval controls.
    train = unmapped(base, vocab, "train") + load(DEFAULT_DATA, "train", args.exp / "inputs")
    if args.job == "controls":
        controls(train, rows, root)
    else:
        with directory_lock(root / "rag"):
            rag(train, rows, root, args.workers)


if __name__ == "__main__":
    main()
