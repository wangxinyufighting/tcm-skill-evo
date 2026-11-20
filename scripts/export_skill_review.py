"""导出专家评阅表（v9 第 3 版 15.8）。

  python scripts/export_skill_review.py --run_dir runs/sl_kechuan --n 60 --out review/sl_kechuan

从学到的技能卡（含总纲卡，不含种子卡）按战绩分三层各抽三分之一：好于 S0（diff_s0 均值 > 0）、不如 S0（≤ 0）、尚未使用。
- <out>/skill_review.csv：每行一张卡（卡片全文、来源病例的描述和原方），不含战绩；评分列留空。
- <out>/skill_review_key.csv：只有卡片 id 与分层标签，评阅完成后再合并。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from tcmskill.config import to_cfg
from tcmskill.data import Resources
from tcmskill.skilllib.card import Library
from tcmskill.utils import stable_shuffle

SCORE_COLS = ["像不像医生的思路（1–5）", "医理是否正确（1–5）", "是否可迁移到其他病例（1–5）", "有无编造或硬凑（是/否）", "备注"]
LAYERS = ("好于 S0", "不如 S0", "尚未使用")


def layer_of(card) -> str:
    md = card.mean_delta()
    if not card.record or md is None:
        return "尚未使用"
    return "好于 S0" if md > 0 else "不如 S0"


def sample(lib, n: int, seed: int) -> list[tuple[str, str]]:
    by = {k: [] for k in LAYERS}
    for sid in sorted(lib.learned(), key=lambda s: int(s[1:])):
        by[layer_of(lib.cards[sid])].append(sid)
    per = {k: n // 3 + (1 if i < n % 3 else 0) for i, k in enumerate(LAYERS)}
    out = []
    for k in LAYERS:
        out += [(sid, k) for sid in stable_shuffle(by[k], seed)[: per[k]]]
    return stable_shuffle(out, seed + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    cfg = to_cfg(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    res = Resources(cfg)
    lib = Library.from_json(json.loads((run_dir / "library.json").read_text(encoding="utf-8")))
    picks = sample(lib, args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "skill_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["卡片 id", "卡片全文", "来源病例描述", "来源病例原方"] + SCORE_COLS)
        for sid, _ in picks:
            c = lib.cards[sid]
            descs = "\n".join(f"{s}：{res.text(res.cases[s])}" for s in c.sources)
            golds = "\n".join(f"{s}：{'、'.join(res.cases[s].herbs)}" for s in c.sources)
            w.writerow([sid, lib.render(sid, record=False, status=False), descs, golds] + [""] * len(SCORE_COLS))
    with open(out / "skill_review_key.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["卡片 id", "分层"])
        w.writerows(sorted(picks, key=lambda x: int(x[0][1:])))
    counts = {k: sum(1 for _, layer in picks if layer == k) for k in LAYERS}
    print(f"已导出 {len(picks)} 张：" + "、".join(f"{k} {v}" for k, v in counts.items()) + f" → {out}")
    if len(picks) < args.n:
        print(f"注意：某些层的卡不够，实际只有 {len(picks)} 张")


if __name__ == "__main__":
    main()
