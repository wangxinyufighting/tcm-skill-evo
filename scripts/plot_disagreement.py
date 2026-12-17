"""Show reader-specific effects of identical edits on the same five test partitions."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import GREY, INK, MUTED, RUST, TEAL

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default="Microsoft YaHei")
    font = p.parse_args().font
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    folder = Path("docs/case_skills/disagreement")
    data = read_json(folder / "paired.json")
    labels = {"agent": "本轮自学", "hidden": "隐藏反馈", "grid": "固定搜索", "online": "逐窗选优",
              "prior": "上轮自学", "prior_agree": "上轮加一致要求",
              "strict": "严格读法", "strict_agree": "严格加一致要求"}
    fig, ax = plt.subplots(figsize=(11.0, 6.55))
    fig.subplots_adjust(left=.193, right=.697, top=.754, bottom=.18)
    fig.text(.038, .91, "同一批病例，同一条换位规则，收益取决于原有排序", size=16, weight="bold", color=INK)
    fig.text(.038, .838, "五个 PTM 测试划分。每条规则与各自起点不换位相比，右表列出多命中或少命中的标签数。", color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=9, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), ylim=(len(labels)-.52, -.55),
           xlim=(-.225, .322), xticks=[-.2, -.1, 0, .1, .2, .3])
    ax.grid(axis="x", color="#e3edf1", linewidth=.8)
    ax.axvline(0, color=MUTED, lw=1., ls=(0, (3, 3)))
    for r in (3.5, 5.5):
        ax.axhline(r, color="#DAE3EB", lw=.9)
    fig.text(.755, .785, "早期排序", ha="center", color=TEAL, weight="bold")
    fig.text(.883, .785, "当前排序", ha="center", color=RUST, weight="bold")
    fig.text(.193, .785, "逐行 P@5 差值，百分点", color=GREY, size=9.5)
    for i, arm in enumerate(labels):
        for k, color, off, xpos, shape in (("early", TEAL, -.138, .755, "o"), ("current", RUST, .138, .883, "s")):
            v = data["deltas"][arm][k]
            lo, hi = (100*x for x in v["ci95"])
            ax.plot([lo, hi], [i+off]*2, color=color, solid_capstyle="round", lw=2)
            ax.scatter([v["delta"]*100], [i+off], s=40, marker=shape, color=color,
                       edgecolors="white", linewidths=.85, zorder=4)
            n = round(v["delta"]*5*data["n"])
            fig.text(xpos, .754-(.754-.18)*(i+.55)/(len(labels)+.03), f"{n:+d}",
                     va="center", ha="center", weight="bold", color=color, fontsize=11)
    fig.text(.038, .066, "圆点为早期排序器，方块为当前排序器。横线为按规范文本聚类的配对 95% 区间。", size=9.5, color=MUTED)
    fig.text(.038, .024, "事后对照，33,765 次预测，18,362 个文本簇。两个起点的训练历史和候选集有差异。", size=9.5, color=MUTED)
    fig.savefig(folder / "paired.png", dpi=124, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
