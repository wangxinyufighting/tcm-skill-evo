"""病类块的统计与导出（v9 第 3 版 15.1）。

  python scripts/make_block.py --list
  python scripts/make_block.py --block 咳喘 --out data/blocks/咳喘.json

--list 输出每块 train、val、test 前 500、test 其余四部分的例数、近重复比例、平均味数。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.skilllib.blocks import load_blocks, part_stats, split_block

PARTS = (("stream", "train"), ("val", "val"), ("dev_test", "test 前 500"), ("final_test", "test 其余"))


def fmt(st):
    if not st.get("n"):
        return "0 例"
    return f"{st['n']} 例｜近重复 {st['near_dup']:.1%}｜平均 {st['mean_herbs']:.1f} 味"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--blocks", default="configs/blocks.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--block")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_config(args.config, overrides=args.set)
    res = Resources(cfg)
    blocks = load_blocks(args.blocks)
    names = list(blocks) if args.list else [args.block]
    if not args.list and (not args.block or not args.out):
        raise SystemExit("用 --list，或同时给 --block 与 --out")
    total = {"train": len(res.splits["stream_random"]), "val": len(res.splits["val"]), "test": len(res.select("test"))}
    for name in names:
        if name not in blocks:
            raise SystemExit(f"未知块 {name}；可选：{', '.join(blocks)}")
        lists = split_block(res, blocks[name])
        print(f"\n## {name}：{'、'.join(blocks[name])}")
        print(f"训练 {len(lists['stream'])}/{total['train']}（{len(lists['stream']) / total['train']:.1%}）")
        for key, label in PARTS:
            print(f"- {label}：{fmt(part_stats(res, lists[key]))}")
        if args.out:
            out = {"block": name, "words": blocks[name], **lists, "input_mode": res.input_mode}
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"已写出 {args.out}")


if __name__ == "__main__":
    main()
