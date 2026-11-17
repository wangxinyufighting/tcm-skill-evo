"""病类块的统计与导出（v9 指南 14.1）。

  python scripts/make_block.py --list
  python scripts/make_block.py --block 咳喘 --out data/blocks/咳喘.json

先例类型：训练流内按块内其余训练病例判定（PrecedentIndex 排除病例自己），评测列表按块内全部训练病例判定。
同一描述同时出现在训练流与评测列表中的病例保留不动，只统计数量（"有先例"是任务本身的一部分）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.skilllib.blocks import (
    load_blocks,
    part_stats,
    same_text_overlap,
    split_block,
)

PARTS = (("stream", "train"), ("val", "val"), ("dev_test", "test 前 500"), ("final_test", "test 其余"))


def fmt(st):
    if not st.get("n"):
        return "0 例"
    p = st["precedent"]
    return (f"{st['n']} 例｜近重复 {st['near_dup']:.1%}｜先例 唯一 {p['unique']} / 歧义 {p['ambiguous']} / 无 {p['none']}"
            f"｜平均 {st['mean_herbs']:.1f} 味")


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
        ov = same_text_overlap(res, lists)
        print(f"\n## {name}：{'、'.join(blocks[name])}")
        print(f"训练 {len(lists['stream'])}/{total['train']}（{len(lists['stream']) / total['train']:.1%}）")
        for key, label in PARTS:
            st = part_stats(res, lists[key], lists["stream"])
            print(f"- {label}：{fmt(st)}" + ("" if key == "stream" else f"｜与训练流同描述 {ov[key]} 例"))
        if args.out:
            out = {"block": name, "words": blocks[name], **lists, "same_text_overlap": ov,
                   "input_mode": res.input_mode}
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"已写出 {args.out}")


if __name__ == "__main__":
    main()
