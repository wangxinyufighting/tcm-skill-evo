"""病类块（指南 7、12.2、14.1）。"""
from __future__ import annotations

from collections import Counter

import numpy as np
import yaml

from ..decision import PrecedentIndex, text_key


def load_blocks(path="configs/blocks.yaml") -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return {k: list(v) for k, v in (yaml.safe_load(f) or {}).items()}


def in_block(case, text: str, words) -> bool:
    syms = set(case.symptoms or [])
    return any(w in syms or w in text for w in words)


def split_block(res, words) -> dict[str, list[str]]:
    member = {c for c, case in res.cases.items() if in_block(case, res.text(case), words)}
    test_order = res.select("test")
    dev = set(test_order[:500])
    return {"stream": [c for c in res.splits["stream_random"] if c in member],
            "val": [c for c in res.splits["val"] if c in member],
            "dev_test": [c for c in test_order[:500] if c in member],
            "final_test": [c for c in test_order if c in member and c not in dev]}


def same_text_overlap(res, lists) -> dict[str, int]:
    keys = {text_key(res.text(res.cases[c])) for c in lists["stream"]}
    return {k: sum(text_key(res.text(res.cases[c])) in keys for c in lists[k]) for k in ("val", "dev_test", "final_test")}


def part_stats(res, cids, train_cids) -> dict:
    if not cids:
        return {"n": 0}
    near = np.mean([bool((res.cases[c].flags or {}).get("near_dup")) for c in cids])
    kinds = Counter(PrecedentIndex(res, train_cids).kinds(res.get(cids)).values())
    return {"n": len(cids), "near_dup": float(near), "precedent": {k: kinds.get(k, 0) for k in ("unique", "ambiguous", "none")},
            "mean_herbs": float(np.mean([len(res.cases[c].herbs) for c in cids]))}
