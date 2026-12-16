"""SMGCN control using SDPR's PyTorch implementation and ICDE-2020 settings."""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import scipy.sparse as sp
import torch
from sdpr_reference import encode, evaluate, model_sources, optimize_graph

from tcm_evo.caseskills.benchmark import load, mapping
from tcm_evo.io import directory_lock, read_json, save_json

BATCH = 1024


def graph(x, y):
    symptoms, herbs = (sp.csr_matrix(t.numpy()) for t in (x, y))

    def binary(mat, minimum):
        mat.data = (mat.data >= minimum).astype(np.float32)
        mat.eliminate_zeros()
        return mat

    def pairs(mat, k):
        combined = binary(mat.T @ mat, k)
        combined.setdiag(1.)
        return combined.tocsr()

    link = binary(symptoms.T @ herbs, 1)
    adj = sp.bmat([[None, link], [link.T, None]], format="csr")
    adj.setdiag(1.)
    adj = sp.diags(1 / adj.sum(axis=1).A1) @ adj
    return {"norm_adj": adj, "sym_pair_adj": pairs(symptoms, 5), "herb_pair_adj": pairs(herbs, 40),
            "n_users": x.shape[1], "n_items": y.shape[1]}


def control(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    root = args.repo / "data/Herb"
    name = "smgcn_bce" if args.bce else "smgcn"
    train = load(root, "train")
    x = encode([r.cues for r in train], mapping(root / "sym_mapping.txt"))
    y = torch.zeros(len(x), len(train[0].vocabulary))
    for i, row in enumerate(train):
        y[i, list(map(int, row.target.split()))] = 1.
    weights = y.sum(0).unsqueeze(1)
    weights = weights.max() / weights
    cls, _, api = model_sources(args.repo)
    vars(api.args).update(alg_type="SMGCN", attention=0, adj_type="norm", batch_size=BATCH,
                          embed_size=64, fusion="add", layer_size="[128,256]", mlp_layer_size="[256]",
                          regs="[0.007]", lr=2e-4, mess_dropout=[0., 0.], loss_weight=1., verbose=0)
    model = cls(graph(x, y), None)
    optimize_graph(model)
    if args.test:
        epoch = read_json(args.out / "selection.json")["epoch"]
        model.load_state_dict(torch.load(args.out / f"best_{epoch}.pt", weights_only=True))
        evaluate(model, root, "test", args.out / "test" / name, epoch, source=None)
        return
    opt = torch.optim.Adam(model.parameters(), lr=api.args.lr)
    best, selected, history = -1., 0, []
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        for _ in range(len(x) // BATCH + 1):
            idx = torch.tensor(rng.sample(range(len(x)), BATCH))
            opt.zero_grad(set_to_none=True)
            active = x[idx].sum(0).nonzero().flatten()
            ue, ua, ie, sets, _ = model(x[idx], items=y[idx], user_set=active)
            if args.bce:
                # Explicit robustness variant. Keep the graph architecture and L2 penalty.
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    ue @ ie.T, y[idx], reduction="sum") / BATCH
                loss = loss + model.decay * (ua.square().sum() + ie.square().sum()) / (2 * BATCH)
            else:
                losses = model.create_set2set_loss(y[idx], weights, ue, ua, ie, sets, repeat=0, use_const=0)
                loss = sum(losses[:3])
            if not loss.isfinite().all():
                raise ArithmeticError("non-finite loss")
            loss.backward()
            opt.step()
        if epoch % 10:
            continue
        print(epoch, time.monotonic() - start, flush=True)
        metrics = evaluate(model, root, "valid", args.out / "valid" / f"{name}_{epoch}", epoch, source=None)
        history.append({"epoch": epoch, **metrics})
        if metrics["sdpr_p5"] > best:
            best, selected = metrics["sdpr_p5"], epoch
            torch.save(model.state_dict(), args.out / "best.tmp")
            os.replace(args.out / "best.tmp", args.out / f"best_{epoch}.pt")
        save_json(args.out / "selection.json", {"epoch": selected, "history": history, "seed": args.seed,
                                               "bce": args.bce, "patience": args.patience})
        if epoch - selected >= 10 * args.patience:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("runs/upstream/SDPR"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--test", action="store_true")
    p.add_argument("--bce", action="store_true", help="separate unweighted BCE-with-logits variant")
    args = p.parse_args()
    with directory_lock(args.out):
        control(args)


if __name__ == "__main__":
    main()
