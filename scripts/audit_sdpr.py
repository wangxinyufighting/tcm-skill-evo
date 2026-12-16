"""Check optimized operations against the pinned authors' model on training inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from sdpr_reference import (
    embeddings,
    encode,
    negatives,
    off_diagonal,
    optimize_graph,
    upstream,
)
from smgcn_reference import graph

from tcm_evo.caseskills.benchmark import load, mapping
from tcm_evo.io import save_json


@torch.no_grad()
def audit(repo):
    model, attention, _ = upstream(repo)
    model.add_module("attention_layer", attention(model.mlp_predict_weight_size_list[0]))
    root = repo / "data/Herb"
    rows = load(root, "train")
    x = encode([c.cues for c in rows], mapping(root / "sym_mapping.txt"))
    y = torch.zeros(len(rows), model.n_items)
    for i, c in enumerate(rows):
        y[i, list(map(int, c.target.split()))] = 1
    reconstructed = graph(x, y)
    results = {}
    for key in ("norm_adj", "sym_pair_adj", "herb_pair_adj"):
        original = getattr(model, key)
        different = (original - reconstructed[key]).tocoo()
        results[key] = {"original_nnz": original.nnz, "train_nnz": reconstructed[key].nnz,
                        "different_over_1e-6": int((np.abs(different.data) > 1e-6).sum())}
    sample = x[::5000]
    old_u, old_i = embeddings(model, sample)
    optimize_graph(model)
    users, items = embeddings(model, sample)
    hard = model.create_batch_rating(items, users).sort(descending=True).indices
    hard = hard[:, :25].unfold(1, 6, 1).contiguous()
    padded = torch.zeros(len(sample), 60, items.shape[1])
    padded[:, :6] = items[hard[:, 0]]
    pairs = {"users": (users, old_u), "items": (items, old_i),
             "negative_logits": (negatives(model, users, items, hard), model.get_hard_sample(users, items)),
             "correlation": (off_diagonal(padded), model.get_self_correlation(padded))}
    for key, (fast, reference) in pairs.items():
        results[key] = {"n": fast.numel(), "max_abs_error": float((fast - reference).abs().max())}
        torch.testing.assert_close(fast, reference, atol=1e-5, rtol=1e-5)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("runs/upstream/SDPR"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    result = audit(args.repo)
    print(result)
    save_json(args.out, result)


if __name__ == "__main__":
    main()
