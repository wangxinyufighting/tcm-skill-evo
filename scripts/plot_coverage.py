"""Compare net changes under native PTM scoring with a post-hoc short-name sensitivity check."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import INK, MUTED, RUST, TEAL

from tcm_evo.io import digest, read_json


def totals(records, keys):
    folds = [r for s, r in records["studies"].items() if s.isdigit()]
    return [[sum(r[arm][k][key] for r in folds) for key in keys]
            for k in ("5", "20") for arm in ("agent", "full")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default="Microsoft YaHei")
    opts = p.parse_args()
    findfont(opts.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": opts.font, "axes.unicode_minus": False, "font.size": 10})
    folder = Path("docs/case_skills/fragments/coverage")
    changes, nested, scores = [read_json(folder / f"{k}.json") for k in ("changes", "nested", "scores")]
    if not changes["scores"] == nested["scores"] == digest(scores):
        raise ValueError("mismatched outcomes")
    raw = totals(changes, ("added", "removed", "net"))
    sense = totals(nested, ("short_added", "short_removed", "other_net"))
    if any(a-b != x-y+other for (a, b, _), (x, y, other) in zip(raw, sense, strict=True)):
        raise ValueError("incorrect breakdown")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.05))
    fig.subplots_adjust(left=.16, right=.957, top=.67, bottom=.23, wspace=.22)
    fig.text(.04, .891, "补齐 58 个缺标项后，增益集中在名称嵌套的短标签", size=16, color=INK, weight="bold")
    fig.text(.04, .795, "与补全前相同病例的预测相比。五个 PTM 划分共 33,765 次预测，单位为净增的正确标签数。", color=MUTED)
    titles = ("按 PTM 参考原样计分", "只统计没有被较长参考名包含的命中")
    labels = ["前五  ·  学习终版", "前五  ·  直接补全", "前二十  ·  学习终版", "前二十  ·  直接补全"]
    for j, (ax, table) in enumerate(zip(axes, (raw, sense), strict=True)):
        ax.spines[:].set_visible(False)
        ax.set_title(titles[j], loc="left", pad=12, color=INK, size=11.5, weight="bold")
        ax.set(yticks=range(4), yticklabels=labels if not j else [""]*4, xticks=[], xlim=(-85, 153), ylim=(3.52, -.55))
        ax.tick_params(axis="both", length=0, pad=9, labelcolor=MUTED)
        ax.axhline(1.5, color="#dae5ed", lw=.9)
        ax.axvline(0, color=MUTED, lw=.9)
        for i, (_, _, v) in enumerate(table):
            color = TEAL if v > 0 else RUST
            ax.barh(i, v, height=.47, color=color)
            ax.text(v+(4 if v > 0 else -4), i, f"{v:+d}", color=color, ha="left" if v > 0 else "right",
                    va="center", weight="bold")
    fig.text(.04, .105, "右图只做事后敏感性检查。若参考中一个标签是另一个标签的严格子串，短标签不给分。预测原样保留，空位不补。",
             size=9.3, color=MUTED)
    fig.text(.04, .048, "名称重叠不能确定条目是否重复。两图使用同一尺度，均以对应计分方式下的原有程序为零点。",
             size=9.3, color=MUTED)
    fig.savefig(folder / "labels.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
