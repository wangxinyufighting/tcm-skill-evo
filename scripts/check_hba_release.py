"""Check feasibility of direct HBA-Net inference. Do not infer edge IDs from learned weights."""
from __future__ import annotations

import hashlib
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean, stdev

import _bootstrap  # noqa: F401
from hba_cases import BASE, DATA, ROOT, SEEDS, SOURCE, cases, freeze, pinned

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

REV = "f33c1b57840b724b5ebd3f7a6d81bca001394a72"
WEIGHTS = "0c320ca62749c0046cbc97184bd4058d393587accab83fed8bb2c3052f74b685"
NEEDED = ("data/ptm/hyperedges_symptom.json", "data/ptm/hyperedges_symptom_herb.json", "src/hyperedge_mining.py")


def describe(train):
    if not train or any(c.split != "train" or not c.cues or len(set(c.cues)) != len(c.cues) for c in train):
        raise ValueError("invalid training rows")
    counts = Counter(pair for c in train for pair in combinations(sorted(c.cues), 2))
    if not counts:
        raise ValueError("no observed pairs")
    # Definition 1 compares the support to the mean over distinct observed pairs.
    n, total = len(counts), sum(counts.values())
    rejected = sum(v*n < total for v in counts.values())
    singles = sum(v == 1 for v in counts.values())
    herbs = Counter(h for r in train for h in r.herbs)
    return {"rows": len(train), "pair_types": n, "occurrences": total, "mean": total/n, "below": rejected,
            "singletons": singles, "definition1": rejected/n, "drop_one": singles/n,
            "missing_s": 390-len({s for r in train for s in r.cues}),
            "missing_h": len(train[0].vocabulary)-len(herbs), "rare": sum(n <= 10 for n in herbs.values())}


def checkpoint():
    import torch

    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "--name-only", "-r", REV],
                                      encoding="utf8").splitlines()
    file = ROOT / "results/best_model.pth"
    if hashlib.sha256(file.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("unexpected checkpoint")
    state = torch.load(file, map_location="cpu", weights_only=True)
    shapes = {k: list(state[k].shape) for k in
              ("node_embedding.0.weight", "ht_layer.Z", "ht_layer.hhgn1.H_values", "ht_layer.hhgn2.H_values")}
    return {"revision": REV, "absent": [v for v in NEEDED if v not in tracked],
            "sha256": WEIGHTS, "tensors": shapes, "keys": sorted(state)}


def main():
    pinned(ROOT / "src/split_utils.py", SOURCE)
    pinned(ROOT / "data/ptm/ptm_data.json", DATA)
    index = read_json(BASE / "dataset.json")
    published = read_json(Path("docs/case_skills/renewal/submitted.json"))
    if index["data"] != DATA or index["source"] != SOURCE:
        raise ValueError("unverified training IDs")
    runs = {}
    for seed in SEEDS:
        key = str(seed)
        split = index["seeds"][key]["train"]
        if digest(plan(cases(BASE, seed, "test"))) != published["studies"][key]["plan"]:
            raise ValueError("different testing inputs")
        runs[key] = {**describe(cases(BASE, seed, "train", blind=False)), "train": digest(split),
                     "test_plan": published["studies"][key]["plan"]}
    mean = {k: [fmean(v[k] for v in runs.values()), stdev(v[k] for v in runs.values())]
            for k in ("definition1", "drop_one", "missing_s", "missing_h", "rare")}
    result = {"code": digest(Path(__file__).read_text(encoding="utf8")), "release": checkpoint(),
              "runs": runs, "summary": mean, "dataset": digest(index)}
    freeze(Path("docs/case_skills/renewal/hba_release.json"), result)
    print(mean)


if __name__ == "__main__":
    main()
