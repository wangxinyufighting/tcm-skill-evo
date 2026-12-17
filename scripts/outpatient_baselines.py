"""Frozen supervised comparators fitted solely on revealed training visits."""
from __future__ import annotations

import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import scipy
import sklearn
from outpatient_history import ROOT, hashes, history, m, o, store_arrays
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression

from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, directory_lock, read_json


def design(prefix, rows):
    parts = [m.features(prefix, rows, k) for k in ("cc", "hpi", "dx", "form")]
    x, q = [hstack([weight*a for weight, a in zip((.5, 1., .25, .25), side, strict=True)],
                   format="csr") for side in zip(*parts, strict=True)]
    keep = np.flatnonzero(np.asarray(x.getnnz(0)) >= 5)
    return x[:, keep], q[:, keep]


def logistic(x, y, q):
    x, q = x.astype(float), q.astype(float)

    def run(target):
        if np.all(target == target[0]):
            return np.full(q.shape[0], float(target[0]))
        model = LogisticRegression(solver="liblinear", C=4., random_state=42, tol=.001)
        return model.fit(x, target).predict_proba(q)[:, 1]

    with ThreadPoolExecutor(max_workers=3) as pool:
        return m.top(np.stack(list(pool.map(run, y.T)), axis=1))


def mlp(x, y, q):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index = np.argsort(-np.asarray(x.getnnz(0)), kind="stable")[:8192]
    a, b = [v[:, index].toarray().astype(np.float32) for v in (x, q)]
    net = nn.Sequential(nn.Linear(a.shape[1], 128), nn.ReLU(), nn.Dropout(.15), nn.Linear(128, y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    loss = nn.BCEWithLogitsLoss()
    targets = torch.from_numpy(y.astype(np.float32))
    out = {}
    for epoch in range(1, 17):
        net.train()
        for part in torch.randperm(len(a)).split(256):
            opt.zero_grad(set_to_none=True)
            score = net(torch.from_numpy(a[part.numpy()]))
            loss(score, targets[part]).backward()
            opt.step()
        if epoch in (8, 16):
            net.eval()
            with torch.no_grad():
                out[f"mlp{epoch}"] = m.top(net(torch.from_numpy(b)).numpy())
    return out


def released(rows):
    if not rows or any(r.split != "test" for r in rows):
        raise ValueError("public predictions exist only for the test cohort")
    mapping = {v: i for i, v in enumerate(o.vocabulary())}
    result = {}
    for name in o.FILES:
        if not name.startswith(("B", "R0")):
            continue
        found = {}
        for line in o.readfile(name).splitlines():
            record = json.loads(line)
            key = record["rid"]
            _, sep, text = record["output"].partition("【中药处方】")
            tokens = text.split()
            if not sep or len(set(tokens)) != 15 or len(tokens) != 15 or key in found:
                raise ValueError("unexpected supplied predictions")
            found[key] = sorted(mapping[t] for t in tokens)
        if set(found) != {r.cid for r in rows}:
            raise ValueError("prediction misalignment")
        result[name[:2]] = np.array([found[r.cid] for r in rows], np.int16)
    return result


def fit():
    import torch

    prefix, y, _, _ = history()
    rows = o.load("val")+o.load("test")
    x, q = design(prefix, rows)
    print("train", x.shape, "queries", q.shape, flush=True)
    scores = {"logistic": logistic(x, y, q)}
    print("logistic finished", flush=True)
    scores.update(mlp(x, y, q))
    record = {"training": o.plan(prefix), "feedback": array_hash(y), "queries": o.plan(rows),
              "code": digest(Path(__file__).read_text(encoding="utf8")), "features": x.shape[1],
              "rankings": hashes(scores), "versions": [str(v) for v in (
                  platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__, torch.__version__)]}
    o.freeze(ROOT / "trained/meta.json", record)
    store_arrays(ROOT / "trained/models.npz", scores)
    print(record["versions"])


def saved():
    rows = {s: o.load(s) for s in ("val", "test")}
    with np.load(ROOT / "trained/models.npz", allow_pickle=False) as f:
        result = dict(f)
    meta = read_json(ROOT / "trained/meta.json")
    training = read_json(o.DOCS / "evidence.json")["final"]
    if (hashes(result) != meta["rankings"] or o.plan(rows["val"]+rows["test"]) != meta["queries"]
            or meta["training"] != training["rows"] or meta["feedback"] != training["labels"]
            or meta["code"] != digest(Path(__file__).read_text(encoding="utf8"))):
        raise ValueError("changed training")
    n = len(rows["val"])
    return meta, {"val": {k: v[:n] for k, v in result.items()}, "test": {k: v[n:] for k, v in result.items()}}


if __name__ == "__main__":
    with directory_lock(ROOT / "trained"):
        fit()
