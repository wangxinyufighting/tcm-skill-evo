"""Run the released SDPR S1 checkpoint and train S2 with the upstream model on CPU.

Use the exact source checkout documented in docs/case_skills.md. No upstream
dataset loader, precomputed predictions or test-label-dependent inference.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import _bootstrap  # noqa: F401
import numpy as np
import scipy.sparse as sp
import torch

from tcm_evo.caseskills.benchmark import load, mapping, publish, queries
from tcm_evo.io import directory_lock, read_json, save_json

CHECKPOINT = "218d216b1db3f54d0cd469abcc4dc2ee452b5ef690a4b36f0460776462ca2901"
SOURCES = {
    "model/SMGCN.py": "91048ad90cc38a8933330f906631f3eaf136a6225c314a54009539d43641a260",
    "model/Attention_layer.py": "ae56692f7f82044f945f663864a46c51321b77a1738d3c44608ca11206ae7bfe",
    "model/__init__.py": "99371f393b9a52ddc477d2c55f37028213f5e8ac937e116090f5b7ed6ba10dbd",
    "utils/helper.py": "846a664bd5ad40c09196e7f7c031af7a6a32a98fa3a0a2b7b214839873f8dc17",
    "utils/__init__.py": "58f9a14a99ab96477f706c26b506f7f8c06e06d85db61e67b3603b3d9b9331ef",
}
BATCH = 512


def model_sources(root):
    for path, expected in SOURCES.items():
        if hashlib.sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"unexpected SDPR source {path}")
    # Bypass the CLI parser and the eager train/test global in utils.batch_test.
    mod = ModuleType("utils.batch_test")
    mod.args = SimpleNamespace(device=torch.device("cpu"), step=6, max_step_len=26,
                               attention=1, t=0.3, co_lamda=1e-6, save_tail="", contrast_reg=1.)
    mod.data_generator = SimpleNamespace(max_item_len=60, n_items=753)
    sys.modules[mod.__name__] = mod
    sys.path.insert(0, str(root.resolve()))
    from model.Attention_layer import SelfAttention
    from model.SMGCN import SMGCN
    sys.path.pop(0)
    return SMGCN, SelfAttention, mod


def upstream(root):
    SMGCN, SelfAttention, mod = model_sources(root)
    path, = (root / "weights-CLEPR").rglob("model.pkl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("unexpected S1 checkpoint")
    allowed = [SMGCN, torch.nn.ParameterDict, (sp.csr_matrix, "scipy.sparse.csr.csr_matrix"),
               (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               np.ndarray, np.dtype, type(np.dtype("int32")), type(np.dtype("float32")),
               type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        model = torch.load(path, map_location="cpu", weights_only=True)
    model.weights = torch.nn.ParameterDict(model.weights._parameters)
    model.device = mod.args.device
    print("S1", model.alg_type, model.batch_size, model.decay, model.mess_dropout, flush=True)
    return model, SelfAttention, mod.data_generator


def encode(cues, symptoms):
    x = torch.zeros((len(cues), len(symptoms)))
    ids = {s: i for i, s in enumerate(symptoms)}
    for i, group in enumerate(cues):
        x[i, [ids[c] for c in group]] = 1
    return x


@torch.no_grad()
def embeddings(model, x):
    return model(x, pos_items=range(model.n_items), train=False)


def evaluate(model, root, split, out, epoch, source=CHECKPOINT):
    rows = load(root, split)
    keys = queries(rows)
    x = encode(keys.values(), mapping(root / "sym_mapping.txt"))
    users, items = embeddings(model, x)
    scores = model.create_batch_rating(items, users)
    indices = scores.argsort(descending=True, stable=True)[:, :20].tolist()
    herbs = rows[0].vocabulary
    rankings = {key: [herbs[i] for i in rank] for key, rank in zip(keys, indices)}
    return publish(out, rows, rankings, epoch=epoch, s1_sha256=source)


def optimize_graph(model):
    # Same sparse matrices, omit the 100-way CPU partition and reuse the conversion.
    def as_tensor(mat):
        coo = mat.tocoo()
        indices = torch.tensor(np.stack((coo.row, coo.col)), dtype=torch.long)
        return torch.sparse_coo_tensor(indices, torch.tensor(coo.data, dtype=torch.float32), coo.shape)

    adj = [as_tensor(model.norm_adj)]
    pairs = {id(m): as_tensor(m) for m in (model.sym_pair_adj, model.herb_pair_adj)}
    model.n_fold = 1
    model._split_A_hat = lambda _: adj
    model._convert_sp_mat_to_sp_tensor = lambda m: pairs[id(m)]


def off_diagonal(emb):
    unit = torch.nn.functional.normalize(emb, dim=-1, eps=1e-8)
    gram = torch.bmm(unit, unit.transpose(1, 2))
    return (gram - torch.diag_embed(gram.diagonal(dim1=1, dim2=2))).square().sum() / 2


def negatives(model, users, items, ids):
    # Each of the 20 sliding windows contains six real (unmasked) items.
    # Masked padding contributes zero. Batch only unique recipes to save RAM.
    unique, inverse = torch.unique(ids.reshape(-1, 6), dim=0, return_inverse=True)
    vecs = []
    for chunk in unique.split(1024):
        values = items[chunk]
        mask, keep, _ = model.get_attention_mask(values)
        encoded, _ = model.attention_layer(values, attention_mask=mask, value_attention_mask=keep)
        vecs.append(encoded.sum(1) / keep.mean(2).sum(1, keepdim=True))
    sets = torch.cat(vecs)[inverse].reshape(len(users), 20, -1)
    return (sets * users[:, None, :]).sum(-1)


def train(model, generator, root, out, epochs, patience):
    rows = load(root, "train")
    x = encode([r.cues for r in rows], mapping(root / "sym_mapping.txt"))
    labels = {k: i for i, k in enumerate(queries(rows))}
    groups = torch.tensor([labels[r.key] for r in rows])
    y = torch.zeros(len(rows), model.n_items)
    ids = torch.full((len(rows), 60), model.n_items)
    for i, row in enumerate(rows):
        herbs = list(map(int, row.target.split()))
        ids[i, :len(herbs)] = torch.tensor(herbs)
        y[i, herbs] = 1.
    freq = y.double().sum(0).unsqueeze(1)
    weights = (freq.max() / freq).float()
    if not weights.isfinite().all():
        raise ValueError("S1 vocabulary and training rows differ")
    # Upstream takes hard negatives from a separate, unchanging S1 model.
    frozen_users, frozen_items = embeddings(model, x)
    hard = model.create_batch_rating(frozen_items, frozen_users).sort(descending=True).indices
    hard = hard[:, :25].unfold(1, 6, 1).contiguous()
    model.get_self_correlation = off_diagonal
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    rng = random.Random(1234)
    history, start, best, selected = [], 0, -1., 0
    state_path = out / "state.pt"
    if state_path.exists():
        saved = torch.load(state_path, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"])
        history, start, best, selected = (saved[k] for k in ("history", "epoch", "best", "selected"))
    for epoch in range(start + 1, epochs + 1):
        then = time.monotonic()
        for _ in range(len(x) // BATCH + 1):
            idx = torch.tensor(rng.sample(range(len(x)), BATCH))
            optimizer.zero_grad(set_to_none=True)
            generator.train_positive_list = groups[idx].tolist()
            present = x[idx].sum(0).nonzero().flatten()
            ue, all_u, ie, sets, cor = model(x[idx], item_padding_set=ids[idx],
                                             items=y[idx], user_set=present)
            neg = negatives(model, frozen_users[idx], frozen_items, hard[idx])
            losses = model.create_set2set_loss(y[idx], weights, ue, all_u, ie, sets, use_const=1,
                                                logits_user_neg=neg, cor_value=cor)
            loss = sum(losses)
            if not torch.isfinite(loss).all():
                raise ArithmeticError("non-finite S2 loss")
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch} {time.monotonic()-then:.1f}s last loss {loss.item():.6f}", flush=True)
        if epoch % 10:
            continue
        metrics = evaluate(model, root, "valid", out / "valid" / f"s2_{epoch}", epoch)
        history.append({"epoch": epoch, **metrics})
        if metrics["sdpr_p5"] > best:
            selected, best = epoch, metrics["sdpr_p5"]
            torch.save(model.state_dict(), out / "best.tmp")
            os.replace(out / "best.tmp", out / f"best_{epoch}.pt")
        torch.save({"epoch": epoch, "optimizer": optimizer.state_dict(), "model": model.state_dict(),
                        "best": best, "selected": selected, "rng": rng.getstate(), "history": history}, out / "state.tmp")
        os.replace(out / "state.tmp", state_path)
        save_json(out / "selection.json", {"epoch": selected, "history": history})
        if epoch - selected >= patience * 10:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("runs/upstream/SDPR"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    model, attention, generator = upstream(args.repo)
    root = args.repo / "data/Herb"
    with directory_lock(args.out):
        optimize_graph(model)
        split = "test" if args.test else "valid"
        evaluate(model, root, split, args.out / split / "s1", 0)
        model.add_module("attention_layer", attention(model.mlp_predict_weight_size_list[0]))
        if args.test:
            epoch = read_json(args.out / "selection.json")["epoch"]
            model.load_state_dict(torch.load(args.out / f"best_{epoch}.pt", weights_only=True))
            evaluate(model, root, split, args.out / split / "s2", epoch)
        else:
            train(model, generator, root, args.out, args.epochs, args.patience)


if __name__ == "__main__":
    main()
