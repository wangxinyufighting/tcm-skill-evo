"""病类块（第 3 版 8、13.2、15.1）。"""
from __future__ import annotations

import numpy as np
import yaml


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


def part_stats(res, cids) -> dict:
    if not cids:
        return {"n": 0}
    near = np.mean([bool((res.cases[c].flags or {}).get("near_dup")) for c in cids])
    return {"n": len(cids), "near_dup": float(near), "mean_herbs": float(np.mean([len(res.cases[c].herbs) for c in cids]))}
