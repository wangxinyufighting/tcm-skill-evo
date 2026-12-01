"""病类块（第 3 版 8、13.2、15.1）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

def load_blocks(path="configs/blocks.yaml") -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return {k: list(v) for k, v in (yaml.safe_load(f) or {}).items()}


def in_block(case, text: str, words) -> bool:
    syms = set(case.symptoms or [])
    return any(w in syms or w in text for w in words)


def split_block(res, words) -> dict[str, list[str]]:
    member = {c for c, case in res.cases.items() if in_block(case, res.text(case), words)} if words else set(res.cases)
    test_order = res.select("test")
    dev = set(test_order[:500])
    return {"stream": [c for c in res.splits["stream_random"] if c in member],
            "val": [c for c in res.splits["val"] if c in member],
            "dev_test": [c for c in test_order[:500] if c in member],
            "final_test": [c for c in test_order if c in member and c not in dev]}


def resolve_block(block_spec: str, res, blocks_path: str = "configs/blocks.yaml") -> dict:
    """支持直接传 JSON 路径、病类块名（如 脾胃、头面五官、全部）或 all（全量数据集）；文件不存在时自动生成。"""
    spec = str(block_spec or "全部").strip()
    p = Path(spec)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    blocks = load_blocks(blocks_path) if Path(blocks_path).is_file() else {}
    stem = "全部" if spec.lower() in ("all", "full", "全部") or p.stem.lower() in ("all", "full", "全部") else p.stem
    if stem in blocks:
        words = blocks[stem]
        lists = split_block(res, words)
        out = {"block": stem, "words": words, **lists, "input_mode": res.input_mode}
        out_path = p if spec.endswith(".json") else Path("data/blocks") / f"{stem}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out
    raise FileNotFoundError(f"找不到块文件或块定义：{block_spec}（可选块：{', '.join(blocks) or '无'}）")

def part_stats(res, cids) -> dict:
    if not cids:
        return {"n": 0}
    near = np.mean([bool((res.cases[c].flags or {}).get("near_dup")) for c in cids])
    return {"n": len(cids), "near_dup": float(near), "mean_herbs": float(np.mean([len(res.cases[c].herbs) for c in cids]))}
