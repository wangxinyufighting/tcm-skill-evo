"""Run the author's pinned test(), dcg_at_k() and ndcg_at_k() on already committed rankings."""
from __future__ import annotations

import argparse
import ast
import hashlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.io import digest, read_json, save_json

SOURCE = "7f7563513a5670b16c48a73f90180cdbc06fd971d3f71c6654b96981e4527108"
TEST = "7b93c20fdf0c8545a6aa845aac661032437d36477d66c20eef58894d164cf3e5"


def original_metrics(path):
    import torch

    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SOURCE:
        raise ValueError("expected exactly SDPR a778503 utils/batch_test.py")
    # Avoid its module-level training-data initialization. The three function bodies are unchanged.
    tree = ast.parse(source, str(path))
    tree.body = [t for t in tree.body if isinstance(t, ast.FunctionDef)
                 and t.name in {"test", "dcg_at_k", "ndcg_at_k"}]
    numpy_compat = SimpleNamespace(zeros=np.zeros, sum=np.sum, log2=np.log2, arange=np.arange,
                                   asfarray=lambda values: np.asarray(values, dtype=float))
    context = {"np": numpy_compat, "torch": torch, "args": SimpleNamespace(gpu_id=0, device="cpu"),
               "Ks": [5, 20], "ITEM_NUM": 753, "data_generator": SimpleNamespace(test_users_padding=None)}
    exec(compile(tree, str(path), "exec"), context)  # noqa: S102 — exact pinned upstream code, never LLM output
    return context["test"]


def references(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != TEST:
        raise ValueError("expected official test_id")
    grouped = defaultdict(list)
    keys = []
    for line in raw.decode().splitlines():
        term, labels = line.strip().split("\t")
        grouped[term].append([int(x) for x in labels.split()])
        keys.append(term)
    return [(x, grouped[x]) for x in keys]


class Frozen:
    """An unfilled rank must be a miss. Reserve distinct IDs that cannot occur in any reference."""

    def __init__(self, rows, rankings):
        idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
        n = len(idx)
        self.values = np.zeros((len(rows), n+20), np.int8)
        self.dummies = 0
        for i, c in enumerate(rows):
            names = rankings[c.key]
            for j in range(20):
                h = idx.get(names[j], n+j) if j < len(names) else n+j
                self.dummies += int(h >= n)
                self.values[i, h] = 20-j

    def __call__(self, *args, **kwargs):
        return None, None

    def create_batch_rating(self, *args):
        return self.values[:, :753] if not self.dummies else self.values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, default=Path("docs/case_skills/readings"))
    p.add_argument("--domain", choices=["original", "extended"], default="original")
    args = p.parse_args()
    exp = args.exp
    dest = args.out / (args.domain+"_test")
    report = read_json(dest / "comparison.json")
    rows = load(DEFAULT_DATA, "test", exp / "inputs")
    groups = references(DEFAULT_DATA / "test_id.txt")
    evaluate = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
    if len(rows) != len(groups) or len(rows) != 3443:
        raise ValueError("different rows")
    arm = exp / "readings" / args.domain / "test"
    paths = {"reader": arm / "reader", "joint": arm / "joint", "joint_static": arm / "joint_static",
             "SDPR": exp / "sdpr/test/s2", "SMGCN42": exp / "smgcn42/test/smgcn",
             "LR": exp / "controls/test/text_lr"}
    result = {"SDPR_source_sha256": SOURCE, "test_id_sha256": TEST, "n": len(rows), "methods": {}}
    for k, folder in paths.items():
        predictions = match(folder / "predictions.json", rows)
        if digest(predictions) != report["rankings"][k]:
            raise ValueError("not the committed rankings")
        model = Frozen(rows, predictions)
        values = evaluate(model, np.zeros((len(rows), 1)), groups, repeat=1)
        metrics = {f"sdpr_{key}{cut}": float(values[source][i])
                   for source, key in (("precision", "p"), ("recall", "r"), ("ndcg", "ndcg"), ("rmrr", "rmrr"))
                   for i, cut in enumerate([5, 20])}
        err = max(abs(value-report["metrics"][k]["all"][name]) for name, value in metrics.items())
        if not err < 1e-10:
            raise ValueError(f"SDPR metric mismatch {k}: {err}")
        result["methods"][k] = {"missing_slots": model.dummies, "metrics": metrics,
                                "rankings": digest(predictions), "max_abs_error": err}
        print(k, metrics["sdpr_p5"], metrics["sdpr_p20"], "max error", err, flush=True)
    save_json(dest / "official.json", result)


if __name__ == "__main__":
    main()
